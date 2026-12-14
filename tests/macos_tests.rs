//! macOS-only tests (compiled with the `macos` feature on macOS).
#![cfg(fern_macos)]

use fern::{
    CalendarTool, RemindersTool, Tool, apple::applescript_date_block,
    context::system::parse_pmset_battery, tools::productivity::parse_datetime_input,
};
use serde_json::json;

#[test]
fn pmset_battery_parser() {
    let sample = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t84%; discharging; 4:12 remaining present: true";
    assert_eq!(
        parse_pmset_battery(sample).as_deref(),
        Some("84%, discharging, 4:12 remaining present: true")
    );
}

#[tokio::test]
async fn calendar_and_reminders_date_parsing_and_validation() {
    let dt = parse_datetime_input("2026-12-14 09:30").unwrap();
    let script = applescript_date_block("dueDate", dt);
    assert!(script.contains("set day of dueDate to 1"));
    assert!(script.contains("set year of dueDate to 2026"));
    assert!(script.contains("set month of dueDate to 12"));
    assert!(script.contains("set day of dueDate to 14"));
    assert!(script.contains("set hours of dueDate to 9"));
    assert!(script.contains("set minutes of dueDate to 30"));

    assert!(parse_datetime_input("2026-12-14").is_ok());
    assert!(parse_datetime_input("14:45").is_ok());
    assert!(parse_datetime_input("not-a-date").is_err());

    let reminders = RemindersTool::new();
    assert!(
        reminders
            .execute(json!({ "action": "create", "title": "" }))
            .await
            .is_err()
    );
    assert!(
        reminders
            .execute(json!({ "action": "complete" }))
            .await
            .is_err()
    );

    let calendar = CalendarTool::new();
    assert!(
        calendar
            .execute(json!({ "action": "create", "title": "Standup" }))
            .await
            .is_err()
    );
    assert!(
        calendar
            .execute(json!({ "action": "create", "title": "Standup", "start": "bad-date" }))
            .await
            .is_err()
    );
}
