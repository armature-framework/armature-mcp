//! Real end-to-end coverage for the `#[mcp]` attribute macro.
//!
//! The trybuild `t.pass()` tests only assert that an annotated function
//! *compiles* (its `main` is empty). This binary instead defines a real
//! `#[mcp]`-annotated tool and drives the actual service to prove that the
//! macro's `inventory::submit!` entry (a) surfaces in the merged `tools/list`
//! output and (b) dispatches through `tools/call` and returns the expected
//! result.

use armature_mcp::mcp;
use armature_mcp::{
    ApiTokenAuth, ContentItem, JsonRpcRequest, McpAuthConfig, McpAuthContext, McpConfig,
    McpService, ToolCallResult, ToolsListResult,
};
use serde::Deserialize;
use std::collections::HashMap;

#[derive(Deserialize)]
struct GreetInput {
    name: String,
}

#[mcp(
    name = "greet_attr_tool",
    description = "Greets the caller by name (integration-test tool)"
)]
async fn greet_attr_tool(input: GreetInput) -> ToolCallResult {
    ToolCallResult::text(format!("Hello, {}!", input.name))
}

fn no_headers() -> HashMap<String, String> {
    HashMap::new()
}

#[tokio::test]
async fn mcp_attribute_tool_appears_in_tools_list() {
    let service = McpService::with_config(McpConfig::new(McpAuthConfig::insecure_none()));
    let request = JsonRpcRequest::new("tools/list");

    let response = service
        .handle_request(request, &no_headers())
        .await
        .expect("a request carrying an id must produce a response");
    assert!(response.error.is_none(), "tools/list returned an error");

    let result: ToolsListResult =
        serde_json::from_value(response.result.expect("result present")).unwrap();

    let tool = result
        .tools
        .iter()
        .find(|t| t.name == "greet_attr_tool")
        .expect("the #[mcp]-annotated tool must surface in tools/list");
    assert_eq!(
        tool.description.as_deref(),
        Some("Greets the caller by name (integration-test tool)")
    );
}

#[tokio::test]
async fn mcp_attribute_tool_dispatches_via_tools_call() {
    let service = McpService::with_config(McpConfig::new(McpAuthConfig::insecure_none()));
    let request = JsonRpcRequest::new("tools/call").with_params(serde_json::json!({
        "name": "greet_attr_tool",
        "arguments": { "name": "Ada" }
    }));

    let response = service
        .handle_request(request, &no_headers())
        .await
        .expect("a request carrying an id must produce a response");
    assert!(response.error.is_none(), "tools/call returned an error");

    let result: ToolCallResult =
        serde_json::from_value(response.result.expect("result present")).unwrap();
    assert!(!result.is_error, "tool call reported an error result");

    // `ContentItem` is `#[non_exhaustive]`, so match with a fallback arm.
    let text = result.content.iter().find_map(|item| match item {
        ContentItem::Text { text } => Some(text.clone()),
        _ => None,
    });
    assert_eq!(text.as_deref(), Some("Hello, Ada!"));
}

#[mcp(
    name = "whoami_attr_tool",
    description = "Returns the calling subject (integration-test tool)"
)]
async fn whoami_attr_tool(_input: serde_json::Value) -> ToolCallResult {
    ToolCallResult::text(
        McpAuthContext::current()
            .and_then(|c| c.subject)
            .unwrap_or_else(|| "none".to_string()),
    )
}

#[tokio::test]
async fn attribute_tool_sees_current_auth() {
    let auth = McpAuthConfig::api_token(ApiTokenAuth::new().with_tokens(["secret-token"]));
    let service = McpService::with_config(McpConfig::new(auth));
    let mut headers = HashMap::new();
    headers.insert(
        "Authorization".to_string(),
        "Bearer secret-token".to_string(),
    );
    let expected = service
        .authenticate(&headers, "tools/call")
        .await
        .unwrap()
        .subject
        .expect("api-token context carries a subject");

    let request = JsonRpcRequest::new("tools/call").with_params(serde_json::json!({
        "name": "whoami_attr_tool",
        "arguments": {}
    }));
    let response = service
        .handle_request(request, &headers)
        .await
        .expect("response");
    assert!(response.error.is_none(), "{:?}", response.error);
    let result: ToolCallResult = serde_json::from_value(response.result.unwrap()).unwrap();
    let text = result.content.iter().find_map(|item| match item {
        ContentItem::Text { text } => Some(text.clone()),
        _ => None,
    });
    assert_eq!(text.as_deref(), Some(expected.as_str()));
}

async fn whoami_text(service: &McpService, headers: &HashMap<String, String>) -> String {
    let request = JsonRpcRequest::new("tools/call").with_params(serde_json::json!({
        "name": "whoami_attr_tool",
        "arguments": {}
    }));
    let response = service
        .handle_request(request, headers)
        .await
        .expect("response");
    assert!(response.error.is_none(), "{:?}", response.error);
    let result: ToolCallResult = serde_json::from_value(response.result.unwrap()).unwrap();
    result
        .content
        .iter()
        .find_map(|item| match item {
            ContentItem::Text { text } => Some(text.clone()),
            _ => None,
        })
        .expect("text content")
}

#[tokio::test]
async fn current_auth_is_none_outside_dispatch() {
    let auth = McpAuthConfig::api_token(ApiTokenAuth::new().with_tokens(["secret-token"]));
    let authed = McpService::with_config(McpConfig::new(auth));
    let mut headers = HashMap::new();
    headers.insert(
        "Authorization".to_string(),
        "Bearer secret-token".to_string(),
    );
    let subject = authed
        .authenticate(&headers, "tools/call")
        .await
        .unwrap()
        .subject
        .expect("api-token context carries a subject");

    // An authenticated dispatch really does see the caller...
    assert_eq!(whoami_text(&authed, &headers).await, subject);
    // ...but nothing is left behind once it returns.
    assert!(McpAuthContext::current().is_none());

    // A later, unauthenticated request must not inherit the previous caller.
    let open = McpService::with_config(McpConfig::new(McpAuthConfig::insecure_none()));
    assert_eq!(whoami_text(&open, &no_headers()).await, "none");
    assert!(McpAuthContext::current().is_none());
}
