//! CalDAV parsing, building, and tool validation tests (no network).

use chrono::{Local, NaiveDate, TimeZone, Timelike, Utc};
use fern::{
    Tool,
    tools::caldav::{
        CalDavCalendarTool, CalDavConfig, CalDavRemindersTool, Collection, build_vevent,
        build_vtodo, escape_text, format_event_list, href_in, mark_todo_completed, match_events,
        move_vevent, move_vevent_to, parse_collections, parse_ical_components, parse_ical_datetime,
        parse_multistatus, parse_property, pick_collection, resolve_href, retitle_vevent,
        server_url, single_event, unescape_text, unfold_lines, xml_unescape,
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
        server: None,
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
        "set caldav_calendar_url or caldav_server in fern.toml"
    );
    for action in ["delete", "move", "rename"] {
        assert_eq!(
            calendar
                .execute(json!({ "action": action, "new_start": "7pm", "new_title": "x" }))
                .await
                .unwrap_err(),
            "which event? give its title or start time"
        );
    }
    assert_eq!(
        calendar
            .execute(json!({ "action": "move", "title": "Standup" }))
            .await
            .unwrap_err(),
        "move needs 'new_start' (when it should start now) or 'shift_minutes'"
    );
    assert_eq!(
        calendar
            .execute(json!({
                "action": "move", "title": "Standup", "new_start": "7pm", "shift_minutes": 30
            }))
            .await
            .unwrap_err(),
        "give either 'new_start' or 'shift_minutes' to move, not both"
    );
    assert_eq!(
        calendar
            .execute(json!({ "action": "move", "title": "Standup", "shift_minutes": -30 }))
            .await
            .unwrap_err(),
        "set caldav_calendar_url or caldav_server in fern.toml"
    );
    assert_eq!(
        calendar
            .execute(json!({ "action": "rename", "title": "Standup" }))
            .await
            .unwrap_err(),
        "rename needs 'new_title'"
    );
    assert_eq!(
        calendar
            .execute(json!({ "action": "rename", "start": "today at 3pm", "new_title": "Sync" }))
            .await
            .unwrap_err(),
        "set caldav_calendar_url or caldav_server in fern.toml"
    );
    assert_eq!(
        calendar
            .execute(json!({ "action": "check" }))
            .await
            .unwrap_err(),
        "calendar check needs the event's 'id'"
    );
    assert_eq!(
        calendar
            .execute(json!({ "action": "check", "id": "a1" }))
            .await
            .unwrap_err(),
        "set caldav_calendar_url or caldav_server in fern.toml"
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
        "set caldav_tasks_url or caldav_server in fern.toml"
    );
    assert_eq!(
        reminders
            .execute(json!({ "action": "create", "title": "Pay rent" }))
            .await
            .unwrap_err(),
        "set caldav_tasks_url or caldav_server in fern.toml"
    );

    // Same ids and actions as the Apple tools.
    let params = calendar.schema().parameters();
    assert_eq!(
        &params["properties"]["action"]["enum"],
        &json!([
            "today", "tomorrow", "day", "upcoming", "create", "move", "rename", "delete"
        ])
    );
    for key in ["new_start", "new_title"] {
        assert_eq!(params["properties"][key]["type"], "string");
    }
    assert_eq!(params["properties"]["shift_minutes"]["type"], "integer");
}

const EDITABLE: &str = "BEGIN:VCALENDAR\r\n\
VERSION:2.0\r\n\
BEGIN:VTIMEZONE\r\n\
TZID:Europe/Paris\r\n\
BEGIN:STANDARD\r\n\
DTSTART:19701025T030000\r\n\
TZOFFSETFROM:+0200\r\n\
TZOFFSETTO:+0100\r\n\
END:STANDARD\r\n\
END:VTIMEZONE\r\n\
BEGIN:VEVENT\r\n\
UID:other\r\n\
DTSTART:20261215T090000Z\r\n\
DTEND:20261215T100000Z\r\n\
SUMMARY:Other event\r\n\
END:VEVENT\r\n\
BEGIN:VEVENT\r\n\
UID:utc-1\r\n\
DTSTAMP:20261201T000000Z\r\n\
DTSTART:20261215T180000Z\r\n\
DTEND:20261215T193000Z\r\n\
SUMMARY:Piano practice\r\n\
LOCATION:Studio\\, room 2\r\n\
X-CUSTOM;X-PARAM=\"a:b\":keep me\r\n\
BEGIN:VALARM\r\n\
TRIGGER:-PT15M\r\n\
DESCRIPTION:alarm\r\n\
END:VALARM\r\n\
END:VEVENT\r\n\
END:VCALENDAR\r\n";

fn local(y: i32, m: u32, d: u32, h: u32, min: u32) -> chrono::NaiveDateTime {
    NaiveDate::from_ymd_opt(y, m, d)
        .unwrap()
        .and_hms_opt(h, min, 0)
        .unwrap()
}

fn event<'a>(
    events: &'a [fern::tools::caldav::IcalComponent],
    uid: &str,
) -> &'a fern::tools::caldav::IcalComponent {
    events
        .iter()
        .find(|e| e.text("UID").as_deref() == Some(uid))
        .unwrap()
}

#[test]
fn moves_utc_event_keeping_duration_and_other_properties() {
    let utc_start = Utc.with_ymd_and_hms(2026, 12, 15, 18, 0, 0).unwrap();
    let old_local = utc_start.with_timezone(&Local).naive_local();
    let new_local = old_local + chrono::Duration::minutes(90);
    let moved = move_vevent(EDITABLE, "utc-1", new_local).unwrap();

    let events = parse_ical_components(&moved, "VEVENT");
    let piano = event(&events, "utc-1");
    let start = piano.start().unwrap().naive_local();
    let end = piano
        .get("DTEND")
        .and_then(parse_ical_datetime)
        .unwrap()
        .naive_local();
    assert_eq!(start, new_local);
    assert_eq!((end - start).num_minutes(), 90, "duration kept");
    // Still written as UTC.
    assert!(piano.get("DTSTART").unwrap().value.ends_with('Z'));
    assert!(moved.contains("DTSTART:20261215T193000Z\r\n"));
    assert!(moved.contains("DTEND:20261215T210000Z\r\n"));

    // Everything else is untouched.
    assert_eq!(piano.text("LOCATION").as_deref(), Some("Studio, room 2"));
    assert_eq!(piano.get("X-CUSTOM").unwrap().param("X-PARAM"), Some("a:b"));
    assert!(moved.contains("X-CUSTOM;X-PARAM=\"a:b\":keep me\r\n"));
    assert!(moved.contains("BEGIN:VALARM\r\nTRIGGER:-PT15M\r\n"));
    assert!(moved.contains("TZID:Europe/Paris\r\n"));
    assert!(
        moved.contains("DTSTART:19701025T030000\r\n"),
        "VTIMEZONE untouched"
    );
    let other = event(&events, "other");
    assert_eq!(other.get("DTSTART").unwrap().value, "20261215T090000Z");

    assert!(move_vevent(EDITABLE, "missing", new_local).is_err());
}

#[test]
fn moves_tzid_floating_and_all_day_events() {
    let ical = "BEGIN:VCALENDAR\r\n\
BEGIN:VEVENT\r\nUID:tz\r\nDTSTART;TZID=Europe/Paris:20261215T180000\r\n\
DTEND;TZID=Europe/Paris:20261215T190000\r\nSUMMARY:Dinner\r\nEND:VEVENT\r\n\
BEGIN:VEVENT\r\nUID:float\r\nDTSTART:20261215T080000\r\nDURATION:PT30M\r\nSUMMARY:Run\r\nEND:VEVENT\r\n\
BEGIN:VEVENT\r\nUID:allday\r\nDTSTART;VALUE=DATE:20261215\r\nDTEND;VALUE=DATE:20261217\r\n\
SUMMARY:Trip\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n";

    // TZID keeps its zone and gets the new wall-clock time.
    let moved = move_vevent(ical, "tz", local(2026, 12, 16, 19, 30)).unwrap();
    assert!(moved.contains("DTSTART;TZID=Europe/Paris:20261216T193000\r\n"));
    assert!(moved.contains("DTEND;TZID=Europe/Paris:20261216T203000\r\n"));

    // Floating stays floating; DURATION is left as is.
    let moved = move_vevent(ical, "float", local(2026, 12, 15, 7, 0)).unwrap();
    assert!(moved.contains("DTSTART:20261215T070000\r\n"));
    assert!(moved.contains("DURATION:PT30M\r\n"));

    // All-day stays all-day, moves by whole days, and keeps its length.
    let moved = move_vevent(ical, "allday", local(2026, 12, 20, 15, 0)).unwrap();
    assert!(moved.contains("DTSTART;VALUE=DATE:20261220\r\n"));
    assert!(moved.contains("DTEND;VALUE=DATE:20261222\r\n"));
}

#[test]
fn refuses_to_edit_repeating_events() {
    let ical = "BEGIN:VCALENDAR\r\n\
BEGIN:VEVENT\r\nUID:r\r\nDTSTART:20261215T090000Z\r\nRRULE:FREQ=WEEKLY\r\nSUMMARY:Weekly\r\nEND:VEVENT\r\n\
END:VCALENDAR\r\n";
    let err = move_vevent(ical, "r", local(2026, 12, 15, 10, 0)).unwrap_err();
    assert!(err.contains("repeating"), "{err}");
    assert!(retitle_vevent(ical, "r", "x").is_err());
}

#[test]
fn renames_with_escaping_and_folding() {
    let renamed = retitle_vevent(EDITABLE, "utc-1", "Lessons, with Ana; bring\\music").unwrap();
    assert!(renamed.contains("SUMMARY:Lessons\\, with Ana\\; bring\\\\music\r\n"));
    let events = parse_ical_components(&renamed, "VEVENT");
    assert_eq!(
        event(&events, "utc-1").summary(),
        "Lessons, with Ana; bring\\music"
    );
    assert_eq!(event(&events, "other").summary(), "Other event");
    assert_eq!(
        event(&events, "utc-1").get("DTSTART").unwrap().value,
        "20261215T180000Z"
    );

    // Long titles are folded at 75 octets and read back intact.
    let long = "a very long title ".repeat(8);
    let renamed = retitle_vevent(EDITABLE, "utc-1", long.trim()).unwrap();
    assert!(renamed.split("\r\n").all(|l| l.len() <= 75));
    let events = parse_ical_components(&renamed, "VEVENT");
    assert_eq!(event(&events, "utc-1").summary(), long.trim());

    // A missing SUMMARY is added.
    let bare = "BEGIN:VCALENDAR\r\nBEGIN:VEVENT\r\nUID:b\r\nDTSTART:20261215T090000Z\r\nEND:VEVENT\r\nEND:VCALENDAR\r\n";
    let renamed = retitle_vevent(bare, "b", "Named").unwrap();
    assert_eq!(
        parse_ical_components(&renamed, "VEVENT")[0].summary(),
        "Named"
    );
}

#[test]
fn matches_events_by_start_time_and_title() {
    let ical = "BEGIN:VCALENDAR\r\n\
BEGIN:VEVENT\r\nUID:1\r\nDTSTART:20261215T150000\r\nSUMMARY:Dentist\r\nEND:VEVENT\r\n\
BEGIN:VEVENT\r\nUID:2\r\nDTSTART:20261215T152000\r\nSUMMARY:Call with Sam\r\nEND:VEVENT\r\n\
BEGIN:VEVENT\r\nUID:3\r\nDTSTART:20261215T170000\r\nSUMMARY:Team sync\r\nEND:VEVENT\r\n\
BEGIN:VEVENT\r\nUID:4\r\nDTSTART:20261216T090000\r\nSUMMARY:Team sync\r\nEND:VEVENT\r\n\
END:VCALENDAR\r\n";
    let events = parse_ical_components(ical, "VEVENT");
    let uids = |m: Vec<&fern::tools::caldav::IcalComponent>| -> Vec<String> {
        m.into_iter().map(|e| e.text("UID").unwrap()).collect()
    };

    // Within 30 minutes, closest first.
    let at = local(2026, 12, 15, 15, 15);
    assert_eq!(uids(match_events(&events, |e| e, "", Some(at))), ["2", "1"]);
    // Time plus title narrows it down.
    assert_eq!(
        uids(match_events(&events, |e| e, "dentist", Some(at))),
        ["1"]
    );
    // Nothing at that time.
    assert!(match_events(&events, |e| e, "dentist", Some(local(2026, 12, 15, 12, 0))).is_empty());
    // Title only: contained either way, then fuzzy.
    assert_eq!(uids(match_events(&events, |e| e, "sync", None)), ["3", "4"]);
    assert_eq!(
        uids(match_events(&events, |e| e, "my dentist appointment", None)),
        ["1"]
    );
    assert_eq!(uids(match_events(&events, |e| e, "sam call", None)), ["2"]);
    assert!(match_events(&events, |e| e, "", None).is_empty());
    // A day without a time ("the one on the 15th"): any event that day.
    // (The caller fetches just that day; here, the 15th's events.)
    let day: Vec<_> = events.iter().take(3).cloned().collect();
    let morning = local(2026, 12, 15, 9, 0);
    assert!(match_events(&day, |e| e, "sync", Some(morning)).is_empty());
    assert_eq!(
        uids(fern::tools::caldav::match_events_in(
            &day,
            |e| e,
            "sync",
            Some(morning),
            true
        )),
        ["3"]
    );

    // One match is picked; several are listed for the user.
    let one = single_event(vec![1], "x", None, |n| n.to_string()).unwrap();
    assert_eq!(one, 1);
    assert_eq!(
        single_event(vec!["A", "B"], "sync", None, |s| s.to_string()).unwrap_err(),
        "several calendar events match 'sync': A; B. ask the user which one"
    );
    assert_eq!(
        single_event(
            Vec::<u8>::new(),
            "",
            Some(local(2026, 12, 15, 15, 0)),
            |n| n.to_string()
        )
        .unwrap_err(),
        "no calendar event at Tue Dec 15, 3:00 PM"
    );
    assert!(
        single_event(vec![1, 2], "", Some(at), |n| n.to_string())
            .unwrap_err()
            .starts_with("several calendar events start around Tue Dec 15, 3:15 PM: 1; 2.")
    );
    assert_eq!(
        single_event(Vec::<u8>::new(), "gym", None, |n| n.to_string()).unwrap_err(),
        "no calendar event matching 'gym'"
    );
}

#[test]
fn moves_with_a_new_end_change_the_length() {
    let utc_start = Utc.with_ymd_and_hms(2026, 12, 15, 18, 0, 0).unwrap();
    let old_local = utc_start.with_timezone(&Local).naive_local();
    // "7 to 10": an hour later, three hours long.
    let new_start = old_local + chrono::Duration::hours(1);
    let new_end = new_start + chrono::Duration::hours(3);
    let moved = move_vevent_to(EDITABLE, "utc-1", new_start, Some(new_end)).unwrap();
    let events = parse_ical_components(&moved, "VEVENT");
    let piano = event(&events, "utc-1");
    let start = piano.start().unwrap().naive_local();
    let end = piano
        .get("DTEND")
        .and_then(parse_ical_datetime)
        .unwrap()
        .naive_local();
    assert_eq!(start, new_start);
    assert_eq!(end, new_end);
    // An end before the start is refused.
    assert!(move_vevent_to(EDITABLE, "utc-1", new_start, Some(old_local)).is_err());
}

const HOME_LISTING: &str = r#"<?xml version="1.0" encoding="utf-8"?>
<d:multistatus xmlns:d="DAV:" xmlns:cal="urn:ietf:params:xml:ns:caldav">
  <d:response><d:href>/dav/calendars/user/me/</d:href>
    <d:propstat><d:prop><d:resourcetype><d:collection/></d:resourcetype></d:prop></d:propstat></d:response>
  <d:response><d:href>/dav/calendars/user/me/personal/</d:href>
    <d:propstat><d:prop><d:resourcetype><d:collection/><cal:calendar/></d:resourcetype>
      <d:displayname>Personal</d:displayname>
      <cal:supported-calendar-component-set><cal:comp name="VEVENT"/></cal:supported-calendar-component-set>
    </d:prop></d:propstat></d:response>
  <d:response><d:href>/dav/calendars/user/me/todo/</d:href>
    <d:propstat><d:prop><d:resourcetype><d:collection/><cal:calendar/></d:resourcetype>
      <d:displayname>Tasks</d:displayname>
      <cal:supported-calendar-component-set><cal:comp name="VTODO"/></cal:supported-calendar-component-set>
    </d:prop></d:propstat></d:response>
</d:multistatus>"#;

#[test]
fn finds_calendars_and_task_lists_in_a_calendar_home() {
    assert_eq!(
        server_url("caldav.fastmail.com/"),
        "https://caldav.fastmail.com"
    );
    assert_eq!(server_url("http://localhost:5232"), "http://localhost:5232");
    let principal = r#"<multistatus xmlns="DAV:"><response><href>/</href><propstat><prop>
        <current-user-principal><href>/principals/me/</href></current-user-principal></prop></propstat></response></multistatus>"#;
    assert_eq!(
        href_in(principal, "current-user-principal").as_deref(),
        Some("/principals/me/")
    );
    let found = parse_collections(
        HOME_LISTING,
        "https://dav.example.com/dav/calendars/user/me/",
    );
    assert_eq!(
        found,
        vec![
            Collection {
                url: "https://dav.example.com/dav/calendars/user/me/personal/".into(),
                name: "Personal".into(),
                events: true,
                tasks: false,
            },
            Collection {
                url: "https://dav.example.com/dav/calendars/user/me/todo/".into(),
                name: "Tasks".into(),
                events: false,
                tasks: true,
            },
        ]
    );
    assert_eq!(pick_collection(&found, false).unwrap().name, "Personal");
    assert_eq!(pick_collection(&found, true).unwrap().name, "Tasks");
}

/// A tiny CalDAV server on localhost: `.well-known` redirects to the
/// principal, which points to a calendar home with one calendar and one task
/// list (and a small event in the calendar).
async fn fake_caldav_server() -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let mut got = 0;
                // Read the head and any body.
                loop {
                    let n = sock.read(&mut buf[got..]).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    got += n;
                    let text = String::from_utf8_lossy(&buf[..got]).to_string();
                    if let Some(head_end) = text.find("\r\n\r\n") {
                        let len = text[..head_end]
                            .lines()
                            .find_map(|l| {
                                l.to_lowercase()
                                    .strip_prefix("content-length:")
                                    .map(|v| v.trim().parse::<usize>().unwrap_or(0))
                            })
                            .unwrap_or(0);
                        if got >= head_end + 4 + len {
                            break;
                        }
                    }
                }
                let req = String::from_utf8_lossy(&buf[..got]).to_string();
                let line = req.lines().next().unwrap_or("");
                let path = line.split_whitespace().nth(1).unwrap_or("/");
                let method = line.split_whitespace().next().unwrap_or("");
                let (status, extra, body) = match (method, path) {
                    (_, "/.well-known/caldav") => ("301 Moved Permanently", "Location: /dav/\r\n".to_owned(), String::new()),
                    ("PROPFIND", "/dav/") => ("207 Multi-Status", String::new(), r#"<d:multistatus xmlns:d="DAV:"><d:response><d:href>/dav/</d:href><d:propstat><d:prop><d:current-user-principal><d:href>/dav/principals/me/</d:href></d:current-user-principal></d:prop></d:propstat></d:response></d:multistatus>"#.to_owned()),
                    ("PROPFIND", "/dav/principals/me/") => ("207 Multi-Status", String::new(), r#"<d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav"><d:response><d:href>/dav/principals/me/</d:href><d:propstat><d:prop><c:calendar-home-set><d:href>/dav/calendars/user/me/</d:href></c:calendar-home-set></d:prop></d:propstat></d:response></d:multistatus>"#.to_owned()),
                    ("PROPFIND", "/dav/calendars/user/me/") => ("207 Multi-Status", String::new(), HOME_LISTING.to_owned()),
                    ("REPORT", "/dav/calendars/user/me/personal/") => ("207 Multi-Status", String::new(), r#"<d:multistatus xmlns:d="DAV:" xmlns:c="urn:ietf:params:xml:ns:caldav"></d:multistatus>"#.to_owned()),
                    _ => ("404 Not Found", String::new(), String::new()),
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\n{extra}Content-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            });
        }
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn finds_the_calendar_on_a_server_by_itself() {
    let server = fake_caldav_server().await;
    let tool = CalDavCalendarTool::new(CalDavConfig {
        calendar_url: None,
        tasks_url: None,
        server: Some(server),
        username: "me".into(),
        password: "secret".into(),
    });
    // An empty calendar today: the lookup worked end to end.
    let out = tool.execute(json!({ "action": "today" })).await.unwrap();
    assert_eq!(out.as_str(), "no calendar events for today");

    // Without a server or URL, the error says what to set.
    let unset = CalDavCalendarTool::new(CalDavConfig {
        calendar_url: None,
        tasks_url: None,
        server: None,
        username: String::new(),
        password: String::new(),
    });
    let err = unset
        .execute(json!({ "action": "today" }))
        .await
        .unwrap_err();
    assert!(err.contains("caldav_server"), "{err}");
}
