//! Opt-in conversation eval: replays real multi-turn sessions against the
//! running LLM server and Needle weights, with stand-in tools (nothing touches
//! the real calendar or volume), and checks the resulting state after each
//! turn, not the wording.
//!
//! Run: `cargo test --release --test conversation_eval -- --ignored --nocapture`
//! (needs llama-server on the configured endpoint and weights/needle3.cact).
#![cfg(fern_macos)]

use std::sync::{Arc, Mutex};

use chrono::{Duration, Local, NaiveDateTime};
use fern::{
    BoxFuture, LlmBackend, Model, SystemBackend, Tool, ToolOutput, ToolSchema, VolumeTool,
    tools::{
        Undo, UndoSlot,
        fast_router::resolve_time_range,
        productivity::{parse_datetime_input, resolve_time_near, with_day},
    },
};
use serde_json::{Value, json};

#[derive(Clone, Debug, PartialEq)]
struct Event {
    id: String,
    title: String,
    start: NaiveDateTime,
    end: NaiveDateTime,
    calendar: String,
}

/// Behaves like the EventKit calendar tool (ids, read-back replies, undo),
/// backed by a list in memory.
struct StandInCalendar {
    schema: ToolSchema,
    events: Mutex<Vec<Event>>,
    next: Mutex<u32>,
    undo: UndoSlot,
}

impl StandInCalendar {
    fn new() -> Self {
        Self {
            schema: fern::apple::CalendarTool::new().schema().clone(),
            events: Mutex::new(Vec::new()),
            next: Mutex::new(1),
            undo: UndoSlot::default(),
        }
    }

    fn describe(e: &Event) -> String {
        format!(
            "'{}' on {}, {}",
            e.title,
            e.calendar,
            fern::apple::eventkit::format_span(e.start, e.end)
        )
    }

    fn find(&self, args: &Value) -> Result<usize, String> {
        let events = self.events.lock().unwrap();
        if let Some(id) = args["id"].as_str() {
            return events
                .iter()
                .position(|e| e.id == id)
                .ok_or_else(|| "that event no longer exists".to_owned());
        }
        let title = args["title"].as_str().unwrap_or("").to_lowercase();
        let at = args["start"]
            .as_str()
            .and_then(|s| parse_datetime_input(s).ok());
        let matches: Vec<usize> = events
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                (title.is_empty()
                    || e.title.to_lowercase().contains(&title)
                    || title.contains(&e.title.to_lowercase()))
                    && at.is_none_or(|at| {
                        (e.start - at).num_minutes().abs() <= 30 || !title.is_empty()
                    })
            })
            .map(|(i, _)| i)
            .collect();
        match matches.as_slice() {
            [i] => Ok(*i),
            [] => Err("no calendar event found".to_owned()),
            _ => Err("several calendar events match. ask the user which one".to_owned()),
        }
    }

    fn run(&self, args: &Value) -> Result<String, String> {
        let action = args["action"].as_str().unwrap_or("");
        let date = args["date"].as_str();
        match action {
            "create" => {
                let title = args["title"].as_str().ok_or("missing title")?.to_owned();
                let start_raw = with_day(args["start"].as_str().ok_or("missing start")?, date);
                let start = parse_datetime_input(&start_raw)?;
                let minutes = args["duration_minutes"].as_i64().unwrap_or(60);
                let calendar = args["calendar"]
                    .as_str()
                    .map(|c| {
                        let mut c = c.to_owned();
                        c[..1].make_ascii_uppercase();
                        c
                    })
                    .unwrap_or_else(|| "Home".to_owned());
                let id = {
                    let mut n = self.next.lock().unwrap();
                    *n += 1;
                    format!("e{n}")
                };
                let event = Event {
                    id: id.clone(),
                    title,
                    start,
                    end: start + Duration::minutes(minutes),
                    calendar,
                };
                let text = format!("added {}", Self::describe(&event));
                self.events.lock().unwrap().push(event.clone());
                self.undo.set(
                    format!("removed {}", Self::describe(&event)),
                    "calendar",
                    json!({ "action": "delete", "id": id }),
                );
                Ok(text)
            }
            "move" => {
                let i = self.find(args)?;
                let mut events = self.events.lock().unwrap();
                let before = events[i].clone();
                let length = before.end - before.start;
                let (start, end) = match (
                    args["new_start"].as_str(),
                    args["new_end"].as_str(),
                    args["shift_minutes"].as_i64(),
                ) {
                    (Some(s), Some(e), _) => resolve_time_range(s, e, before.start)?,
                    (Some(s), None, _) => {
                        let s = resolve_time_near(s, before.start)?;
                        (s, s + length)
                    }
                    (None, _, Some(m)) => {
                        let s = before.start + Duration::minutes(m);
                        (s, s + length)
                    }
                    _ => return Err("move needs new_start or shift_minutes".to_owned()),
                };
                events[i].start = start;
                events[i].end = end;
                self.undo.set(
                    "moved back",
                    "calendar",
                    json!({
                        "action": "move", "id": before.id,
                        "new_start": before.start.format("%Y-%m-%d %H:%M").to_string(),
                        "new_end": before.end.format("%Y-%m-%d %H:%M").to_string(),
                    }),
                );
                Ok(format!("moved {}", Self::describe(&events[i])))
            }
            "rename" => {
                let i = self.find(args)?;
                let new_title = args["new_title"].as_str().ok_or("missing new_title")?;
                let mut events = self.events.lock().unwrap();
                let old = std::mem::replace(&mut events[i].title, new_title.to_owned());
                self.undo.set(
                    "renamed back",
                    "calendar",
                    json!({ "action": "rename", "id": events[i].id, "new_title": old }),
                );
                Ok(format!("renamed '{old}' to {}", Self::describe(&events[i])))
            }
            "delete" => {
                let i = self.find(args)?;
                let gone = self.events.lock().unwrap().remove(i);
                self.undo.set(
                    format!("restored {}", Self::describe(&gone)),
                    "calendar",
                    json!({
                        "action": "create", "title": gone.title,
                        "start": gone.start.format("%Y-%m-%d %H:%M").to_string(),
                        "duration_minutes": (gone.end - gone.start).num_minutes(),
                        "calendar": gone.calendar,
                    }),
                );
                Ok(format!("deleted {}", Self::describe(&gone)))
            }
            "check" => {
                let i = self.find(args)?;
                Ok(format!(
                    "{} is there",
                    Self::describe(&self.events.lock().unwrap()[i])
                ))
            }
            "today" | "tomorrow" | "day" | "upcoming" => Ok(self
                .events
                .lock()
                .unwrap()
                .iter()
                .map(Self::describe)
                .collect::<Vec<_>>()
                .join("; ")),
            other => Err(format!("unknown calendar action '{other}'")),
        }
    }
}

impl Tool for StandInCalendar {
    fn id(&self) -> &str {
        "calendar"
    }
    fn schema(&self) -> &ToolSchema {
        &self.schema
    }
    fn take_undo(&self) -> Option<Undo> {
        self.undo.take()
    }
    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        self.undo.clear();
        let out = self.run(&args).map(ToolOutput::Direct);
        Box::pin(async move { out })
    }
}

/// A stand-in OS volume: setting 0 mutes, like macOS.
struct StandInSystem {
    level: Mutex<u8>,
    muted: Mutex<bool>,
}

impl SystemBackend for StandInSystem {
    fn name(&self) -> &'static str {
        "stand-in"
    }
    fn get_volume(&self) -> BoxFuture<'_, Result<u8, String>> {
        let v = *self.level.lock().unwrap();
        Box::pin(async move { Ok(v) })
    }
    fn set_volume(&self, level: u8) -> BoxFuture<'_, Result<(), String>> {
        *self.level.lock().unwrap() = level;
        if level == 0 {
            *self.muted.lock().unwrap() = true;
        }
        Box::pin(async { Ok(()) })
    }
    fn set_muted(&self, muted: bool) -> BoxFuture<'_, Result<(), String>> {
        *self.muted.lock().unwrap() = muted;
        Box::pin(async { Ok(()) })
    }
    fn get_muted(&self) -> BoxFuture<'_, Result<bool, String>> {
        let m = *self.muted.lock().unwrap();
        Box::pin(async move { Ok(m) })
    }
}

const SYSTEM_PROMPT: &str = "you are fern, the user's personal assistant, living on their computer. \
reply like a quick, warm friend texting back: lowercase, short, no filler.";

struct Session {
    model: Model,
    calendar: Arc<StandInCalendar>,
    system: Arc<StandInSystem>,
}

fn session() -> Session {
    let config = fern::FernConfig::load().unwrap();
    let backend: Arc<dyn LlmBackend> =
        Arc::new(fern::OpenAiCompatBackend::new(config.to_backend_config()).unwrap());
    let mut needle =
        fern::Needle::load_with_config(&config.weights_path, config.to_needle_config()).unwrap();
    let calendar = Arc::new(StandInCalendar::new());
    let system = Arc::new(StandInSystem {
        level: Mutex::new(40),
        muted: Mutex::new(false),
    });
    needle.register_tool_arc(Arc::clone(&calendar) as Arc<dyn Tool>);
    needle.register_tool(
        VolumeTool::new().with_backend(Arc::clone(&system) as Arc<dyn SystemBackend>),
    );
    let model = Model::with_components(backend, SYSTEM_PROMPT, needle)
        .with_conversational_replies(config.conversational_replies);
    Session {
        model,
        calendar,
        system,
    }
}

type Check = Box<dyn Fn(&Session) -> Result<(), String>>;

fn tomorrow_at(h: u32, m: u32) -> NaiveDateTime {
    (Local::now().date_naive() + Duration::days(1))
        .and_hms_opt(h, m, 0)
        .unwrap()
}

/// The only event is `title` on `calendar`, from `start` to `end` tomorrow.
fn event_is(
    title: &'static str,
    calendar: &'static str,
    start: (u32, u32),
    end: (u32, u32),
) -> Check {
    Box::new(move |s| {
        let events = s.calendar.events.lock().unwrap();
        let want = (tomorrow_at(start.0, start.1), tomorrow_at(end.0, end.1));
        match events.as_slice() {
            [e] if e.title.eq_ignore_ascii_case(title)
                && e.calendar.eq_ignore_ascii_case(calendar)
                && (e.start, e.end) == want =>
            {
                Ok(())
            }
            other => Err(format!(
                "want '{title}' on {calendar} {} - {}, have {other:?}",
                want.0, want.1
            )),
        }
    })
}

fn no_events() -> Check {
    Box::new(|s| {
        let events = s.calendar.events.lock().unwrap();
        if events.is_empty() {
            Ok(())
        } else {
            Err(format!("want no events, have {events:?}"))
        }
    })
}

fn volume_is(level: u8, muted: bool) -> Check {
    Box::new(move |s| {
        let now = (
            *s.system.level.lock().unwrap(),
            *s.system.muted.lock().unwrap(),
        );
        if now == (level, muted) {
            Ok(())
        } else {
            Err(format!("want volume {level} muted={muted}, have {now:?}"))
        }
    })
}

fn any() -> Check {
    Box::new(|_| Ok(()))
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the LLM server and Needle weights"]
async fn real_sessions_end_in_the_right_state() {
    let conversations: Vec<(&str, Vec<(&str, Check)>)> = vec![
        (
            "ranges and add it back",
            vec![
                ("hi", any()),
                (
                    "add a calendar event for piano tmr at 6 pm to my work calendar",
                    event_is("piano", "work", (18, 0), (19, 0)),
                ),
                (
                    "change it to 7:30to8",
                    event_is("piano", "work", (19, 30), (20, 0)),
                ),
                (
                    "change it to 8",
                    event_is("piano", "work", (20, 0), (20, 30)),
                ),
                (
                    "change to 7-10",
                    event_is("piano", "work", (19, 0), (22, 0)),
                ),
                ("7-10 pm", event_is("piano", "work", (19, 0), (22, 0))),
                (
                    "change it to 7 to 10 pm i mean",
                    event_is("piano", "work", (19, 0), (22, 0)),
                ),
                ("remove the piano event", no_events()),
                ("add it back", event_is("piano", "work", (19, 0), (22, 0))),
            ],
        ),
        (
            "details after a question",
            vec![
                ("add a calendar event please", no_events()),
                (
                    "piano at 1600 tomorrow to my work cal",
                    event_is("piano", "work", (16, 0), (17, 0)),
                ),
            ],
        ),
        (
            "update it, then remove it",
            vec![
                (
                    "set a calendar event at 6 ppm tomorrow in my work cal for piano practice",
                    event_is("piano practice", "work", (18, 0), (19, 0)),
                ),
                (
                    "actually update it to 7",
                    event_is("piano practice", "work", (19, 0), (20, 0)),
                ),
                (
                    "it isn't there",
                    event_is("piano practice", "work", (19, 0), (20, 0)),
                ),
                (
                    "rename it to piano lesson",
                    event_is("piano lesson", "work", (19, 0), (20, 0)),
                ),
                (
                    "push it back an hour",
                    event_is("piano lesson", "work", (20, 0), (21, 0)),
                ),
                ("remove it", no_events()),
            ],
        ),
        (
            "volume and change it back",
            vec![
                ("set my volume to 0", volume_is(0, true)),
                ("change it back", volume_is(40, false)),
            ],
        ),
    ];

    let mut failures = Vec::new();
    let mut turns = 0;
    for (name, steps) in conversations {
        println!("\n## {name}");
        let mut s = session();
        for (said, check) in steps {
            turns += 1;
            let started = std::time::Instant::now();
            let reply = s
                .model
                .prompt(said)
                .await
                .unwrap_or_else(|e| format!("ERROR {e}"));
            let verdict = check(&s);
            println!(
                "{} {:>5}ms  you: {said}\n         fern: {reply}",
                if verdict.is_ok() { "ok  " } else { "FAIL" },
                started.elapsed().as_millis()
            );
            if let Err(why) = verdict {
                println!("         -> {why}");
                failures.push(format!("{name}: {said:?}: {why}"));
            }
        }
    }
    println!(
        "\n{} of {turns} turns ended in the right state",
        turns - failures.len()
    );
    assert!(failures.is_empty(), "{failures:#?}");
}
