//! CalDAV parsing, building, and tool validation tests (no network).

use chrono::{Local, NaiveDate, TimeZone, Timelike, Utc};
use fern::{
    Tool,
    tools::caldav::{
        CalDavCalendarTool, CalDavConfig, CalDavRemindersTool, build_vevent, build_vtodo,
        escape_text, format_event_list, mark_todo_completed, parse_ical_components,
        parse_multistatus, parse_property, resolve_href, unescape_text, unfold_lines, xml_unescape,
    },
};
use serde_json::json;

const SAMPLE: &str = "BEGIN:VCALENDAR\r\n\
VERSION:2.0\r\n\
BEGIN:VEVENT\r\n\
UID:a1\r\n\
DTSTART:20261214T150000Z\r\n\
SUMMARY:Team sync\\, weekly\r\n\
DESCRIPTION:Line one\\nLine two with a very long description that is folded\r\n  onto the next line\r\n\
BEGIN:VALARM\r\n\
SUMMARY:alarm should be ignored\r\n\
END:VALARM\r\n\
END:VEVENT\r\n\
BEGIN:VEVENT\r\n\
UID:a2\r\n\
DTSTART;TZID=America/New_York:20261214T090000\r\n\
SUMMARY:Standup\r\n\
END:VEVENT\r\n\
BEGIN:VEVENT\r\n\
UID:a3\r\n\
DTSTART;VALUE=DATE:20261215\r\n\
SUMMARY:Holiday\r\n\
END:VEVENT\r\n\
END:VCALENDAR\r\n";

#[test]
fn unfolds_lines_and_unescapes_text() {
    let lines = unfold_lines("SUMMARY:Hello\r\n  world\r\n\t again\r\nUID:x\n");
    assert_eq!(lines, vec!["SUMMARY:Hello world again", "UID:x"]);

    let prop = parse_property("DTSTART;TZID=\"Europe/Paris:odd\";VALUE=DATE-TIME:20261214T090000")
        .unwrap();
    assert_eq!(prop.name, "DTSTART");
    assert_eq!(prop.param("tzid"), Some("Europe/Paris:odd"));
    assert_eq!(prop.value, "20261214T090000");

    assert_eq!(unescape_text("a\\, b\\; c\\\\d\\ne"), "a, b; c\\d\ne");
}

#[test]
fn escape_text_round_trips() {
    for raw in [
        "plain",
        "a, b; c\\d",
        "multi\nline",
        "semi;colon,comma\\slash",
    ] {
        assert_eq!(unescape_text(&escape_text(raw)), raw);
    }
    assert_eq!(escape_text("a,b;c\\d\ne"), "a\\,b\\;c\\\\d\\ne");
}

#[test]
fn parses_vevents_with_utc_tzid_and_all_day_starts() {
    let events = parse_ical_components(SAMPLE, "VEVENT");
    assert_eq!(events.len(), 3);

    assert_eq!(events[0].summary(), "Team sync, weekly");
    assert_eq!(
        events[0].text("DESCRIPTION").as_deref(),
        Some("Line one\nLine two with a very long description that is folded onto the next line")
    );
    // Nested VALARM properties must not leak into the event.
    assert_eq!(
        events[0]
            .properties
            .iter()
            .filter(|p| p.name == "SUMMARY")
            .count(),
        1
    );

    let utc = Utc.with_ymd_and_hms(2026, 12, 14, 15, 0, 0).unwrap();
    assert_eq!(events[0].start(), Some(utc.with_timezone(&Local)));

    // TZID values are treated as local wall-clock time.
    let standup = events[1].start().unwrap();
    assert_eq!((standup.hour(), standup.minute()), (9, 0));
    assert_eq!(
        standup.date_naive(),
        NaiveDate::from_ymd_opt(2026, 12, 14).unwrap()
    );

    let holiday = events[2].start().unwrap();
    assert_eq!(
        holiday.date_naive(),
        NaiveDate::from_ymd_opt(2026, 12, 15).unwrap()
    );
    assert_eq!(holiday.hour(), 0);

    let listed = format_event_list(&events);
    assert!(listed.contains("Standup (2026-12-14 09:00)"));
    assert!(listed.ends_with("Holiday (2026-12-15 00:00)"));
    assert_eq!(listed.matches("; ").count(), 2);
}

#[test]
fn detects_completed_todos() {
    let ical = "BEGIN:VCALENDAR\r\n\
BEGIN:VTODO\r\nUID:1\r\nSUMMARY:Open task\r\nSTATUS:NEEDS-ACTION\r\nEND:VTODO\r\n\
BEGIN:VTODO\r\nUID:2\r\nSUMMARY:Done by status\r\nSTATUS:COMPLETED\r\nEND:VTODO\r\n\
BEGIN:VTODO\r\nUID:3\r\nSUMMARY:Done by timestamp\r\nCOMPLETED:20261201T100000Z\r\nEND:VTODO\r\n\
END:VCALENDAR\r\n";
    let todos = parse_ical_components(ical, "VTODO");
    let open: Vec<bool> = todos.iter().map(|t| t.is_completed()).collect();
    assert_eq!(open, vec![false, true, true]);
    assert!(parse_ical_components(ical, "VEVENT").is_empty());
}

#[test]
fn rewrites_todo_as_completed() {
    let original = "BEGIN:VCALENDAR\r\n\
BEGIN:VTODO\r\nUID:1\r\nSUMMARY:Buy milk\r\nSTATUS:NEEDS-ACTION\r\nPERCENT-COMPLETE:0\r\n\
BEGIN:VALARM\r\nACTION:DISPLAY\r\nEND:VALARM\r\nEND:VTODO\r\nEND:VCALENDAR\r\n";
    let now = Utc.with_ymd_and_hms(2026, 12, 13, 18, 0, 0).unwrap();
    let updated = mark_todo_completed(original, now);

    assert_eq!(updated.matches("STATUS:").count(), 1);
    assert!(updated.contains("STATUS:COMPLETED"));
    assert!(updated.contains("COMPLETED:20261213T180000Z"));
    assert!(updated.contains("PERCENT-COMPLETE:100"));
    assert!(!updated.contains("PERCENT-COMPLETE:0\r"));
    assert!(updated.contains("BEGIN:VALARM\r\nACTION:DISPLAY\r\nEND:VALARM"));

    let todos = parse_ical_components(&updated, "VTODO");
    assert_eq!(todos.len(), 1);
    assert!(todos[0].is_completed());
    assert_eq!(todos[0].summary(), "Buy milk");
}

#[test]
fn builds_parseable_vevent_and_vtodo() {
    let now = Utc.with_ymd_and_hms(2026, 12, 13, 12, 0, 0).unwrap();
    let start = Utc.with_ymd_and_hms(2026, 12, 14, 15, 0, 0).unwrap();
    let end = Utc.with_ymd_and_hms(2026, 12, 14, 16, 0, 0).unwrap();
    let ev = build_vevent(
        "uid-1",
        "Lunch, with Sam; maybe",
        start,
        end,
        Some("Cafe"),
        Some("bring\nnotes"),
        now,
    );
    assert!(ev.contains("DTSTART:20261214T150000Z\r\n"));
    assert!(ev.contains("SUMMARY:Lunch\\, with Sam\\; maybe\r\n"));
    let parsed = parse_ical_components(&ev, "VEVENT");
    assert_eq!(parsed[0].summary(), "Lunch, with Sam; maybe");
    assert_eq!(
        parsed[0].text("DESCRIPTION").as_deref(),
        Some("bring\nnotes")
    );
    assert_eq!(parsed[0].start(), Some(start.with_timezone(&Local)));

    let todo = build_vtodo("uid-2", "Pay rent", Some(start), None, now);
    let parsed = parse_ical_components(&todo, "VTODO");
    assert_eq!(parsed[0].summary(), "Pay rent");
    assert!(!parsed[0].is_completed());
    assert_eq!(parsed[0].due(), Some(start.with_timezone(&Local)));
}

#[test]
fn parses_multistatus_with_prefixes_entities_and_cdata() {
    let xml = r#"<?xml version="1.0" encoding="utf-8"?>
<d:multistatus xmlns:d="DAV:" xmlns:cal="urn:ietf:params:xml:ns:caldav">
  <d:response>
    <d:href>/dav/cal/me/event1.ics</d:href>
    <d:propstat><d:prop>
      <d:getetag>&quot;etag-1&quot;</d:getetag>
      <cal:calendar-data>BEGIN:VCALENDAR&#13;
BEGIN:VEVENT&#13;
SUMMARY:Tom &amp; Jerry &lt;3&#13;
DTSTART:20261214T150000Z&#13;
END:VEVENT&#13;
END:VCALENDAR&#13;
</cal:calendar-data>
    </d:prop></d:propstat>
  </d:response>
  <response xmlns="DAV:">
    <href>https://other.example.com/abs/event2.ics</href>
    <propstat><prop>
      <getetag>"etag-2"</getetag>
      <C:calendar-data xmlns:C="urn:ietf:params:xml:ns:caldav"><![CDATA[BEGIN:VCALENDAR
BEGIN:VEVENT
SUMMARY:<raw> & ready
END:VEVENT
END:VCALENDAR]]></C:calendar-data>
    </prop></propstat>
  </response>
  <d:response>
    <d:href>/dav/cal/me/</d:href>
    <d:propstat><d:prop><d:getetag/></d:prop></d:propstat>
  </d:response>
</d:multistatus>"#;

    let items = parse_multistatus(xml);
    assert_eq!(items.len(), 2, "collection entry without data is skipped");
    assert_eq!(items[0].href, "/dav/cal/me/event1.ics");
    assert_eq!(items[0].etag.as_deref(), Some("\"etag-1\""));
    let ev = parse_ical_components(&items[0].data, "VEVENT");
    assert_eq!(ev[0].summary(), "Tom & Jerry <3");

    assert_eq!(items[1].etag.as_deref(), Some("\"etag-2\""));
    let ev = parse_ical_components(&items[1].data, "VEVENT");
    assert_eq!(ev[0].summary(), "<raw> & ready");

    assert_eq!(
        xml_unescape("a &amp; b &#x41;&#66; &bogus; &"),
        "a & b AB &bogus; &"
    );
}

#[test]
fn resolves_hrefs_against_collection() {
    let col = "https://dav.example.com/cal/me/personal/";
    assert_eq!(
        resolve_href(col, "/cal/me/personal/x.ics"),
        "https://dav.example.com/cal/me/personal/x.ics"
    );
    assert_eq!(
        resolve_href(col, "x.ics"),
        "https://dav.example.com/cal/me/personal/x.ics"
    );
    assert_eq!(
        resolve_href(col, "https://p01.icloud.com/x.ics"),
        "https://p01.icloud.com/x.ics"
    );
}

#[test]
fn config_debug_redacts_password() {
    let cfg = CalDavConfig {
        calendar_url: Some("https://dav.example.com/cal/".to_owned()),
        tasks_url: None,
        username: "me".to_owned(),
        password: "hunter2".to_owned(),
    };
    let dbg = format!("{cfg:?}");
    assert!(dbg.contains("<redacted>"));
    assert!(!dbg.contains("hunter2"));
}

#[tokio::test]
async fn tools_validate_arguments_and_missing_urls() {
    let calendar = CalDavCalendarTool::new(CalDavConfig::default());
    assert_eq!(calendar.id(), "calendar");
    assert_eq!(
        calendar
            .execute(json!({ "action": "create", "start": "tomorrow at 3pm" }))
            .await
            .unwrap_err(),
        "calendar create requires 'title'"
    );
    assert_eq!(
        calendar
            .execute(json!({ "action": "create", "title": "Standup" }))
            .await
            .unwrap_err(),
        "calendar create requires 'start' date/time"
    );
    assert!(
        calendar
            .execute(json!({ "action": "create", "title": "Standup", "start": "bad-date" }))
            .await
            .is_err()
    );
    assert_eq!(
        calendar
            .execute(json!({ "action": "today" }))
            .await
            .unwrap_err(),
        "set caldav_calendar_url in fern.toml"
    );
    assert_eq!(
        calendar
            .execute(json!({ "action": "delete" }))
            .await
            .unwrap_err(),
        "calendar delete requires 'title'"
    );
    assert!(
        calendar
            .execute(json!({ "action": "explode" }))
            .await
            .is_err()
    );

    let reminders = CalDavRemindersTool::new(CalDavConfig::default());
    assert_eq!(reminders.id(), "reminders");
    assert_eq!(
        reminders
            .execute(json!({ "action": "create" }))
            .await
            .unwrap_err(),
        "missing reminder 'title'"
    );
    assert_eq!(
        reminders
            .execute(json!({ "action": "complete" }))
            .await
            .unwrap_err(),
        "missing reminder 'title' to complete"
    );
    assert_eq!(
        reminders
            .execute(json!({ "action": "list" }))
            .await
            .unwrap_err(),
        "set caldav_tasks_url in fern.toml"
    );
    assert_eq!(
        reminders
            .execute(json!({ "action": "create", "title": "Pay rent" }))
            .await
            .unwrap_err(),
        "set caldav_tasks_url in fern.toml"
    );

    // Same ids and actions as the Apple tools (moving events needs EventKit).
    let actions = &calendar.schema().parameters()["properties"]["action"]["enum"];
    assert_eq!(
        actions,
        &json!(["today", "tomorrow", "day", "upcoming", "create", "delete"])
    );
}
