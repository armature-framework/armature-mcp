//! Model Context Protocol (MCP) Support for Armature
//!
//! This crate provides MCP server capabilities for Armature applications,
//! enabling AI clients like Cursor and Claude to discover and invoke tools
//! exposed by your application.
//!
//! # Features
//!
//! - 🔧 **Tool Discovery** - Auto-register tools with `#[mcp]` attribute
//! - 📦 **Resource Exposure** - Share data with AI clients
//! - 🔌 **Auto Endpoint** - `/mcp` endpoint automatically added
//! - 📡 **JSON-RPC 2.0** - Single-request MCP protocol support (batching is
//!   deliberately unsupported; see [Protocol scope](#protocol-scope))
//!
//! # Quick Start
//!
//! ## 1. Add MCP to your application
//!
//! Authentication is required configuration — there is no unauthenticated
//! default. Per-tool scopes are enforced against the authenticated caller.
//!
//! ```ignore
//! use armature_mcp::{ApiTokenAuth, McpAuthConfig, McpRouterExt};
//!
//! let router = Router::new()
//!     .with_mcp_auth(  // Adds the /mcp endpoints
//!         McpAuthConfig::api_token(
//!             ApiTokenAuth::new().add_token_with_scopes(token, ["mcp:read"]),
//!         )
//!         .require_tool_scopes("get_weather", ["mcp:read"]),
//!     )
//!     .get("/", home_handler);
//! ```
//!
//! For local development only, `McpAuthConfig::insecure_none()` disables
//! authentication (and logs a warning). The endpoints also refuse requests
//! whose `Origin` or `Host` header is not allowlisted (see [`McpConfig`]).
//!
//! ## 2. Define MCP tools with the `#[mcp]` attribute
//!
//! ```ignore
//! use armature_mcp::{mcp, ToolCallResult};
//! use serde::{Deserialize, Serialize};
//!
//! #[derive(Deserialize)]
//! struct WeatherInput {
//!     location: String,
//! }
//!
//! #[mcp(
//!     name = "get_weather",
//!     description = "Get current weather for a location"
//! )]
//! async fn get_weather(input: WeatherInput) -> ToolCallResult {
//!     let weather = fetch_weather(&input.location).await;
//!     ToolCallResult::text(format!("Weather in {}: {}", input.location, weather))
//! }
//! ```
//!
//! ## 3. Register tools with the macro
//!
//! ```ignore
//! use armature_mcp::register_mcp_tool;
//!
//! struct MyTools;
//!
//! register_mcp_tool!(
//!     MyTools,
//!     "calculate",
//!     "Perform a calculation",
//!     r#"{"type": "object", "properties": {"expression": {"type": "string"}}}"#,
//!     calculate_handler
//! );
//! ```
//!
//! # OAuth discovery
//!
//! For OAuth-based MCP connectors, publish RFC 9728 protected-resource
//! metadata and make `initialize` demand credentials, so the client's first
//! request gets the `401` + `WWW-Authenticate` challenge that starts discovery:
//!
//! ```ignore
//! use armature_mcp::{McpAuthConfig, McpConfig, ProtectedResourceMetadata};
//!
//! let config = McpConfig::new(
//!     McpAuthConfig::oauth2(oauth)
//!         .allow_init_unauthenticated(false), // default is unchanged: allowed
//! )
//! .with_resource_metadata(
//!     ProtectedResourceMetadata::new("https://api.example.com/mcp", "https://api.example.com")
//!         .with_scopes(["mcp:read", "mcp:write"]),
//! );
//! ```
//!
//! This serves `/.well-known/oauth-protected-resource` (and the `/mcp`-suffixed
//! form) and adds `resource_metadata="..."` to every challenge. Missing or
//! rejected credentials answer `401` ([`McpError::Unauthorized`]); a valid token
//! lacking scope answers `403` with `error="insufficient_scope"`
//! ([`McpError::InsufficientScope`]). `tools/list`, `resources/list` and
//! `prompts/list` return only what the caller's scopes permit.
//!
//! # Knowing who is calling
//!
//! Provider traits receive the caller as `auth: &McpAuthContext`:
//!
//! ```ignore
//! use armature_mcp::{McpAuthContext, McpToolProvider, Result, ToolCallResult, ToolDefinition};
//!
//! #[async_trait::async_trait]
//! impl McpToolProvider for MyTools {
//!     fn tools(&self) -> Vec<ToolDefinition> {
//!         vec![ToolDefinition::new("whoami", Some("Who am I?"), serde_json::json!({"type": "object"}))
//!             .with_title("Who am I")]
//!     }
//!
//!     async fn call_tool(
//!         &self,
//!         auth: &McpAuthContext,
//!         name: &str,
//!         _arguments: serde_json::Value,
//!     ) -> Result<ToolCallResult> {
//!         Ok(ToolCallResult::text(format!("{name}: {:?}", auth.subject)))
//!     }
//! }
//! ```
//!
//! Providers hold runtime application state. Register them on an
//! [`McpService`] and mount that service over HTTP with
//! [`McpController::from_service`]:
//!
//! ```ignore
//! use std::sync::Arc;
//! use armature_mcp::{McpConfig, McpController, McpService};
//!
//! let service = McpService::with_config(config)
//!     .with_tool_provider(Arc::new(MyTools))
//!     .with_resource_provider(Arc::new(MyResources))
//!     .with_prompt_provider(Arc::new(MyPrompts));
//! let controller = McpController::from_service(service);
//! ```
//!
//! `#[mcp]` handlers cannot take the caller as a parameter; read it with
//! [`McpAuthContext::current()`] (task-local: it is **not** inherited by
//! `tokio::spawn`, so capture it first):
//!
//! ```ignore
//! use armature_mcp::{mcp, McpAuthContext, ToolCallResult};
//!
//! #[mcp(name = "whoami", description = "Report the caller")]
//! async fn whoami(_input: serde_json::Value) -> ToolCallResult {
//!     let who = McpAuthContext::current().and_then(|a| a.subject);
//!     ToolCallResult::text(format!("{who:?}"))
//! }
//! ```
//!
//! `#[mcp]` / `register_mcp_tool!` tools have no title or annotations yet; use
//! a [`McpToolProvider`] with [`ToolDefinition::with_annotations`] for those.
//!
//! ## Resource templates
//!
//! [`McpResourceProvider::resource_templates`] advertises RFC 6570 level-1
//! templates via `resources/templates/list`. A scope requirement keyed by a
//! template also guards concrete reads that match it, and fails closed on any
//! URI starting with the template's literal prefix (the text before the first
//! `{`; plain string prefix, not segment-bounded; only the scheme compares
//! case-insensitively, and with no scheme the prefix is case-sensitive), so
//! `crm://contacts/1/` or `CRM://contacts/1` need the scope too. Consequently
//! `crm://c{id}` also guards `crm://companies/1`, and a nested template such
//! as `crm://contacts/{id}/notes` also requires the scope of its parent
//! `crm://contacts/{id}`. A template with an empty prefix
//! applies to every URI. Providers should still serve only exact expansions
//! of their templates and reject anything else in `read_resource`.
//!
//! # Protocol version
//!
//! `initialize` negotiates one of [`SUPPORTED_PROTOCOL_VERSIONS`]
//! (`2025-06-18`, `2025-03-26`, `2024-11-05`), answering with the client's
//! version if supported and [`MCP_PROTOCOL_VERSION`] otherwise.
//! `GET /mcp` with `Accept: text/event-stream` answers `405` (no
//! server-initiated stream is offered).
//!
//! # Protocol Endpoints
//!
//! When using `with_mcp_auth()` / `with_mcp_config()`, the following endpoints are added:
//!
//! | Method | Path | Description |
//! |--------|------|-------------|
//! | POST | `/mcp` | JSON-RPC 2.0 endpoint for MCP requests |
//! | GET | `/mcp` | Server info and capabilities |
//! | GET | `/mcp/tools` | List available tools |
//! | GET | `/mcp/resources` | List available resources |
//! | GET | `/.well-known/oauth-protected-resource[/mcp]` | RFC 9728 metadata (when configured) |
//!
//! # MCP Methods Supported
//!
//! - `initialize` - Initialize the MCP connection
//! - `tools/list` - List available tools
//! - `tools/call` - Invoke a tool
//! - `resources/list` - List available resources
//! - `resources/read` - Read a resource
//! - `resources/templates/list` - List resource templates
//! - `prompts/list` - List available prompts
//! - `prompts/get` - Render a prompt
//! - `ping` - Health check
//! - `notifications/initialized`, `notifications/cancelled` - accepted no-ops
//!
//! # Protocol scope
//!
//! - **Notifications**: a request without an `id` is a JSON-RPC notification.
//!   Per JSON-RPC 2.0 §4.1 the server never replies to one: the method is
//!   dispatched for its side effects and `POST /mcp` answers `202 Accepted`
//!   with an empty body.
//! - **Batching**: JSON-RPC batches (a top-level JSON array) are **not**
//!   supported. Such a payload is rejected with `-32600 Invalid Request`.
//!   Send one request per HTTP POST.
//!
//! # Example Request
//!
//! ```json
//! {
//!   "jsonrpc": "2.0",
//!   "id": 1,
//!   "method": "tools/list"
//! }
//! ```
//!
//! # Example Response
//!
//! ```json
//! {
//!   "jsonrpc": "2.0",
//!   "id": 1,
//!   "result": {
//!     "tools": [
//!       {
//!         "name": "get_weather",
//!         "description": "Get current weather for a location",
//!         "inputSchema": {
//!           "type": "object",
//!           "properties": {
//!             "location": { "type": "string" }
//!           },
//!           "required": ["location"]
//!         }
//!       }
//!     ]
//!   }
//! }
//! ```

pub mod auth;
pub mod controller;
pub mod error;
pub mod metadata;
pub mod prompt;
pub mod resource;
pub mod service;
pub mod tool;
pub mod types;

// Re-export inventory for macro usage
pub use inventory;

// Re-export the `#[mcp]` attribute macro
pub use armature_proc_macro::mcp;

// Re-export main types
pub use auth::{
    ApiTokenAuth, JwtAuth, McpAuthConfig, McpAuthContext, McpAuthMethod, McpAuthenticator,
    OAuth2Auth,
};
pub use controller::{McpController, McpRouterExt};
pub use error::{McpError, Result};
pub use metadata::ProtectedResourceMetadata;
pub use prompt::{McpPromptEntry, McpPromptProvider, McpPromptRegistry, PromptHandlerFnPtr};
pub use resource::{McpResourceEntry, McpResourceProvider, McpResourceRegistry};
pub use service::{MCP_PROTOCOL_VERSION, McpConfig, McpService, SUPPORTED_PROTOCOL_VERSIONS};
pub use tool::{McpToolEntry, McpToolProvider, McpToolRegistry, ToolHandlerFn, ToolHandlerFnPtr};
pub use types::*;

/// Prelude module for convenient imports
pub mod prelude {
    pub use crate::auth::{ApiTokenAuth, JwtAuth, McpAuthConfig, McpAuthContext, OAuth2Auth};
    pub use crate::controller::{McpController, McpRouterExt};
    pub use crate::error::{McpError, Result};
    pub use crate::metadata::ProtectedResourceMetadata;
    pub use crate::prompt::{McpPromptEntry, McpPromptProvider, McpPromptRegistry};
    pub use crate::resource::{McpResourceEntry, McpResourceProvider, McpResourceRegistry};
    pub use crate::service::{McpConfig, McpService};
    pub use crate::tool::{McpToolEntry, McpToolProvider, McpToolRegistry};
    pub use crate::types::{
        ContentItem, PromptDefinition, PromptGetResult, PromptMessage, ResourceContent,
        ResourceDefinition, ToolAnnotations, ToolCallResult, ToolDefinition,
    };
    pub use crate::{register_mcp_prompt, register_mcp_resource, register_mcp_tool};
}
