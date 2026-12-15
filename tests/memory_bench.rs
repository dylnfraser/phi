//! Memory bench: does a question find the memory that answers it, without
//! sharing its words? Compares keyword retrieval (`MemoryStore::retrieve_relevant`)
//! with retrieval by meaning (`MemoryIndex::recall`), and checks that unrelated
//! messages don't pull memories in. Thresholds are picked on the even-numbered
//! questions and reported on the odd-numbered ones.
//!
//! ```bash
//! cargo test --release --test memory_bench -- --ignored --nocapture
//! ```

use fern::{MemoryIndex, MemoryStore, tools::semantic::load_embedder};

const MEMORIES: &[(&str, &str)] = &[
    ("wifi password", "hunter2"),
    ("home city", "denver"),
    ("sister", "maya, lives in boulder"),
    ("allergies", "peanuts and shellfish"),
    ("car", "blue 2019 honda civic, plate 7KX-221"),
    ("locker number", "214 at the gym"),
    ("doctor", "dr. patel at city health"),
    ("anniversary", "august 12"),
    ("coffee order", "oat flat white"),
    ("work", "designer at acme, office on 5th street"),
    ("dog", "a beagle named biscuit"),
    ("gate code", "4471"),
    ("favorite band", "boygenius"),
    ("shoe size", "10.5"),
    ("parking spot", "level 3, spot 41"),
    ("mom birthday", "may 3"),
];

/// Question, and the memory that answers it (`None`: nothing should come up).
const QUESTIONS: &[(&str, Option<&str>)] = &[
    (
        "what's the password for the internet",
        Some("wifi password"),
    ),
    ("what's the wifi code again", Some("wifi password")),
    ("where do i live", Some("home city")),
    ("what city am i in", Some("home city")),
    ("what's my sister's name", Some("sister")),
    ("where does maya live", Some("sister")),
    ("what am i allergic to", Some("allergies")),
    ("can i eat a peanut butter cookie", Some("allergies")),
    ("what's my license plate", Some("car")),
    ("what kind of car do i drive", Some("car")),
    ("which locker is mine", Some("locker number")),
    ("who's my physician", Some("doctor")),
    ("when's our anniversary", Some("anniversary")),
    ("how do i like my coffee", Some("coffee order")),
    ("order me my usual coffee", Some("coffee order")),
    ("where do i work", Some("work")),
    ("what's my job", Some("work")),
    ("what's my dog called", Some("dog")),
    ("what's the code for the gate", Some("gate code")),
    ("who's my favorite band", Some("favorite band")),
    ("what size shoes do i wear", Some("shoe size")),
    ("where did i park", Some("parking spot")),
    ("when is mom's birthday", Some("mom birthday")),
    ("what's my pet's breed", Some("dog")),
    ("tell me a joke", None),
    ("what's the weather like", None),
    ("set a timer for 10 minutes", None),
    ("how does photosynthesis work", None),
    ("play some jazz", None),
    ("ugh, long day", None),
];

fn store(name: &str) -> MemoryStore {
    let path = std::env::temp_dir().join(format!(
        "fern-memory-bench-{name}-{}.json",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let store = MemoryStore::load(&path).unwrap();
    for (k, v) in MEMORIES {
        store.set(*k, *v).unwrap();
    }
    store
}

#[test]
#[ignore = "needs weights/potion-base-8M; run with --ignored --nocapture"]
fn recall() {
    let store = store("recall");
    let index = MemoryIndex::new(load_embedder("weights/potion-base-8M").unwrap());
    // (questions answered with the right memory first, among top 5, unrelated
    // questions that pulled something in), for the given rows.
    let score = |rows: &[&(&str, Option<&str>)], find: &dyn Fn(&str) -> Vec<String>| {
        let (mut first, mut top5, mut false_hits) = (0, 0, 0);
        for (q, want) in rows {
            let got = find(q);
            match want {
                Some(key) => {
                    first += usize::from(got.first().is_some_and(|k| k == key));
                    top5 += usize::from(got.iter().any(|k| k == key));
                }
                None => false_hits += usize::from(!got.is_empty()),
            }
        }
        (first, top5, false_hits)
    };
    let half = |odd: bool| -> Vec<&(&str, Option<&str>)> {
        QUESTIONS
            .iter()
            .enumerate()
            .filter(|(i, _)| (i % 2 == 1) == odd)
            .map(|(_, q)| q)
            .collect()
    };
    let keywords = |q: &str| -> Vec<String> {
        store
            .retrieve_relevant(q, 5)
            .into_iter()
            .map(|(k, _)| k)
            .collect()
    };
    let by_meaning = |t: f32| {
        let index = &index;
        let store = &store;
        move |q: &str| -> Vec<String> {
            index
                .recall(store, q, 5, t)
                .into_iter()
                .map(|(k, _, _)| k)
                .collect()
        }
    };
    // Pick the threshold on the even half: most right-first answers minus false hits.
    let tune = half(false);
    let best = (10..=70)
        .step_by(5)
        .map(|t| t as f32 / 100.0)
        .max_by_key(|&t| {
            let (first, _, fh) = score(&tune, &by_meaning(t));
            first as i64 * 2 - fh as i64 * 3
        })
        .unwrap();
    println!(
        "threshold picked on the even half: {best:.2} (default {:.2})",
        fern::context::memory::RECALL_MIN_SIMILARITY
    );
    for (name, rows) in [
        ("even (tuning)", half(false)),
        ("odd (held out)", half(true)),
    ] {
        let answerable = rows.iter().filter(|r| r.1.is_some()).count();
        let unrelated = rows.len() - answerable;
        let (f, t5, fh) = score(&rows, &keywords);
        println!(
            "{name}: keywords  right first {f}/{answerable}, in top 5 {t5}/{answerable}, unrelated pulled something {fh}/{unrelated}"
        );
        let (f, t5, fh) = score(
            &rows,
            &by_meaning(fern::context::memory::RECALL_MIN_SIMILARITY),
        );
        println!(
            "{name}: meaning   right first {f}/{answerable}, in top 5 {t5}/{answerable}, unrelated pulled something {fh}/{unrelated}"
        );
        // What Fern uses: matches by meaning first, then keyword matches.
        let both = |q: &str| -> Vec<String> {
            let mut got = by_meaning(fern::context::memory::RECALL_MIN_SIMILARITY)(q);
            for k in keywords(q) {
                if !got.contains(&k) {
                    got.push(k);
                }
            }
            got.truncate(5);
            got
        };
        let (f, t5, fh) = score(&rows, &both);
        println!(
            "{name}: both      right first {f}/{answerable}, in top 5 {t5}/{answerable}, unrelated pulled something {fh}/{unrelated}"
        );
    }
    for (q, want) in QUESTIONS {
        let got = by_meaning(fern::context::memory::RECALL_MIN_SIMILARITY)(q);
        let ok = match want {
            Some(k) => got.first().map(String::as_str) == Some(*k),
            None => got.is_empty(),
        };
        if !ok {
            println!("  MISS {q:?}: want {want:?}, got {got:?}");
        }
    }
}

#[test]
#[ignore = "needs weights/potion-base-8M; run with --ignored --nocapture"]
fn references() {
    let store = store("references");
    let index = MemoryIndex::new(load_embedder("weights/potion-base-8M").unwrap());
    for (phrase, want) in [
        ("home", Some("home city")),
        ("my sister", Some("sister")),
        ("work", Some("work")),
        ("my doctor", Some("doctor")),
        ("paris", None),
        ("the office", None),
        ("jazz", None),
    ] {
        let got = index.resolve(&store, phrase).map(|(k, _)| k);
        println!(
            "{} {phrase:?} -> {got:?}",
            if got.as_deref() == want {
                "ok  "
            } else {
                "MISS"
            }
        );
    }
}
