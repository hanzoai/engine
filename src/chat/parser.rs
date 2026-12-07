use crate::chat::types::{Message, Role, ToolCall, ToolResult};

/// Validates and repairs multi-turn tool-result sequences.
/// Ensures that every tool_result is correctly paired with a preceding assistant tool_call.
pub fn sanitize_tool_sequence(messages: &mut Vec<Message>) -> Result<(), String> {
    let mut pending_calls: Vec<String> = Vec::new();

    for (i, msg) in messages.iter().enumerate() {
        match msg.role {
            Role::Assistant => {
                if let Some(calls) = &msg.tool_calls {
                    for call in calls {
                        pending_calls.push(call.id.clone());
                    }
                }
            }
            Role::Tool => {
                let tool_id = msg.tool_call_id.as_ref().ok_or("Missing tool_call_id in tool message")?;
                if !pending_calls.contains(tool_id) {
                    return Err(format!("Orphaned tool result for ID: {}", tool_id));
                }
                pending_calls.retain(|id| id != tool_id);
            }
            _ => {}
        }
    }
    Ok(()) // Sequence is valid
}