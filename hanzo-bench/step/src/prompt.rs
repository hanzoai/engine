//! A desktop step: the screen's elements are the prefix, the question the suffix.

const ROLES: [&str; 6] = [
    "button",
    "link",
    "text field",
    "checkbox",
    "menu item",
    "tab",
];
const VERBS: [&str; 10] = [
    "Save", "Open", "Delete", "Share", "Export", "Rename", "Archive", "Search", "Send", "Attach",
];
const NOUNS: [&str; 11] = [
    "draft", "report", "folder", "message", "invoice", "photo", "note", "event", "contact", "file",
    "project",
];

/// `nonce` leads the text, so a different nonce shares no cached prefix.
pub fn screen(nonce: usize, elements: usize) -> String {
    let mut s = format!(
        "Screen {nonce}. You operate a Mac. Elements of the frontmost window, one per line as number, role, label, position. Pick the element for the next step and reply with its number only.\n"
    );
    for i in 0..elements {
        s.push_str(&format!(
            "[{}] {} \"{} {} {}\" at ({}, {})\n",
            i + 1,
            ROLES[i % ROLES.len()],
            VERBS[(i * 7 + 3) % VERBS.len()],
            NOUNS[(i * 5 + 1) % NOUNS.len()],
            i + 2,
            40 + (i * 37) % 1300,
            80 + (i * 23) % 780,
        ));
    }
    s
}

pub fn question(i: usize) -> String {
    format!(
        "Goal: {} the {} number {}. Which element next?",
        VERBS[i % VERBS.len()],
        NOUNS[(i * 3) % NOUNS.len()],
        i + 2
    )
}

/// Asks for a long answer, so that 256 tokens of decode are there to time.
pub const LONG: &str = "Write out, in full sentences and without stopping, a numbered explanation of what each of the first sixty elements above would do if clicked.";

pub const LOOK: &str =
    "What is in this screenshot? Name the main window and one button, in one sentence.";
