//! Forty choice-of-8 cases: five windows, eight goals each. The eight
//! candidates lead each window; the rest of the screen follows, so the
//! prepared prefix is that of a real desktop step (about 1,500 tokens).

pub struct Window {
    pub candidates: [&'static str; 8],
    /// A goal and the number (1 to 8) of the element that serves it.
    pub goals: [(&'static str, usize); 8],
}

pub const WINDOWS: [Window; 5] = [
    Window {
        candidates: [
            "button \"Reply\"",
            "button \"Forward\"",
            "button \"Delete\"",
            "button \"Archive\"",
            "button \"Compose\"",
            "text field \"Search mail\"",
            "button \"Flag\"",
            "button \"Attach\"",
        ],
        goals: [
            ("Answer the sender of this message", 1),
            ("Send this message on to a colleague", 2),
            ("Throw this message away", 3),
            ("Move this message out of the inbox but keep it", 4),
            ("Start a new email", 5),
            ("Find the invoice email from last month", 6),
            ("Mark this message to follow up later", 7),
            ("Add a file to the email", 8),
        ],
    },
    Window {
        candidates: [
            "button \"Back\"",
            "button \"Forward\"",
            "button \"New Folder\"",
            "button \"Share\"",
            "button \"List view\"",
            "button \"Icon view\"",
            "text field \"Search\"",
            "button \"Move to Trash\"",
        ],
        goals: [
            ("Return to the folder I was just in", 1),
            ("Go ahead again to the folder I came back from", 2),
            ("Make a place to group these files", 3),
            ("Send this file to someone over AirDrop", 4),
            ("Show the files as rows with dates and sizes", 5),
            ("Show the files as large pictures", 6),
            ("Find the file named budget", 7),
            ("Delete the selected file", 8),
        ],
    },
    Window {
        candidates: [
            "button \"Save\"",
            "button \"Undo\"",
            "button \"Redo\"",
            "button \"Bold\"",
            "button \"Italic\"",
            "button \"Print\"",
            "button \"Find and Replace\"",
            "button \"Insert Table\"",
        ],
        goals: [
            ("Keep my changes on disk", 1),
            ("Take back the last thing I typed", 2),
            ("Bring back what I just undid", 3),
            ("Make the selected words heavier", 4),
            ("Slant the selected words", 5),
            ("Put this document on paper", 6),
            ("Change every 'colour' to 'color'", 7),
            ("Lay these figures out in rows and columns", 8),
        ],
    },
    Window {
        candidates: [
            "button \"Reload\"",
            "button \"New Tab\"",
            "button \"Close Tab\"",
            "text field \"Address\"",
            "button \"Bookmark\"",
            "button \"Downloads\"",
            "button \"History\"",
            "button \"Zoom In\"",
        ],
        goals: [
            ("Fetch the page again", 1),
            ("Open another empty page beside this one", 2),
            ("Get rid of the page I am on", 3),
            ("Go to hanzo.ai", 4),
            ("Remember this page for later", 5),
            ("Find the file I just saved from the web", 6),
            ("See the pages I visited yesterday", 7),
            ("Make the text on the page bigger", 8),
        ],
    },
    Window {
        candidates: [
            "button \"Today\"",
            "button \"New Event\"",
            "button \"Next week\"",
            "button \"Previous week\"",
            "button \"Month view\"",
            "button \"Day view\"",
            "button \"Invite\"",
            "button \"Delete Event\"",
        ],
        goals: [
            ("Jump to the current date", 1),
            ("Put a dentist appointment on the calendar", 2),
            ("Look at the week after this one", 3),
            ("Look at what happened the week before", 4),
            ("See the whole month at once", 5),
            ("See only the hours of one date", 6),
            ("Ask Maria to join this meeting", 7),
            ("Cancel and remove this meeting", 8),
        ],
    },
];

pub fn screen(w: &Window) -> String {
    let mut s = String::from(
        "You operate a Mac. Elements of the frontmost window, one per line as number, role, label. Pick the element that serves the goal and reply with its number only.\n",
    );
    for (i, c) in w.candidates.iter().enumerate() {
        s.push_str(&format!("[{}] {} at ({}, 52)\n", i + 1, c, 60 + i * 90));
    }
    // The rest of the window: static rows that serve none of the goals.
    for i in 9..58 {
        s.push_str(&format!(
            "[{i}] static text \"row {i}: {} KB, modified {} days ago\" at (300, {})\n",
            i * 37 % 900,
            i % 29 + 1,
            80 + i * 12
        ));
    }
    s
}

pub fn question(goal: &str) -> String {
    format!("Goal: {goal}. Which element next?")
}

/// The cases as JSON, for another runtime to use the same ones.
pub fn write(path: &str) -> anyhow::Result<()> {
    let cases: Vec<_> = WINDOWS
        .iter()
        .flat_map(|w| w.goals.iter().map(|(g, n)| serde_json::json!({"system": screen(w), "user": question(g), "targets": ["1","2","3","4","5","6","7","8"], "answer": n.to_string()})))
        .collect();
    std::fs::write(path, serde_json::to_string_pretty(&cases)?)?;
    Ok(())
}
