//! MCP Service implementation
//!
//! Handles JSON-RPC 2.0 requests for the Model Context Protocol.

use crate::auth::{McpAuthConfig, McpAuthContext, authenticate};
use crate::error::{McpError, Result};
use crate::metadata::ProtectedResourceMetadata;
use crate::prompt::{McpPromptProvider, McpPromptRegistry};
use crate::resource::{McpResourceProvider, McpResourceRegistry};
use crate::tool::{McpToolProvider, McpToolRegistry};
use crate::types::*;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// Parse a request body into a [`JsonRpcRequest`], or the JSON-RPC error
/// response to send instead (batch / malformed).
pub(crate) fn parse_body(body: &[u8]) -> std::result::Result<JsonRpcRequest, Box<JsonRpcResponse>> {
    // A top-level JSON array is a JSON-RPC batch. Batching is not
    // supported (documented at the crate root). The payload is
    // well-formed JSON, so `-32600 Invalid Request` is the honest code
    // here — `-32700 Parse error` would misreport it.
    if body.iter().copied().find(|b| !b.is_ascii_whitespace()) == Some(b'[') {
        return Err(Box::new(JsonRpcResponse::error(
            None,
            JsonRpcError::invalid_request("Batch requests are not supported"),
        )));
    }
    serde_json::from_slice::<JsonRpcRequest>(body).map_err(|e| {
        Box::new(JsonRpcResponse::error(
            None,
            JsonRpcError::parse_error(e.to_string()),
        ))
    })
}

/// Newest MCP protocol version this server speaks.
pub const MCP_PROTOCOL_VERSION: &str = "2025-06-18";

/// Every MCP protocol version this server can negotiate, newest first.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

/// Maximum number of items returned per page by the `tools/list`,
/// `resources/list` and `prompts/list` handlers.
const LIST_PAGE_SIZE: usize = 100;

/// Hosts accepted in the `Host` header by default: loopback only.
const DEFAULT_ALLOWED_HOSTS: [&str; 3] = ["localhost", "127.0.0.1", "::1"];

/// Configuration for the MCP service
///
/// There is no `Default`: authentication must be chosen explicitly with
/// [`McpConfig::new`]. Use [`McpAuthConfig::insecure_none`] for local
/// development without credentials.
///
/// # Origin and Host validation
///
/// The MCP Streamable HTTP transport requires servers to validate `Origin` to
/// prevent DNS-rebinding attacks from browsers. The HTTP controller enforces:
///
/// - **`Origin`**: a request with no `Origin` header (non-browser clients) is
///   allowed; a request whose `Origin` is not in
///   [`allowed_origins`](Self::allowed_origins) is refused with `403`. The
///   list is empty by default, so every cross-origin browser request is
///   refused until origins are added with
///   [`with_allowed_origins`](Self::with_allowed_origins).
/// - **`Host`**: the host name (port ignored) must be in
///   [`allowed_hosts`](Self::allowed_hosts), which defaults to `localhost`,
///   `127.0.0.1` and `::1`. A server reachable under any other name must list
///   it with [`with_allowed_hosts`](Self::with_allowed_hosts).
///   [`allow_any_host`](Self::allow_any_host) disables the check (behind a
///   reverse proxy that already validates `Host`).
///
/// ```
/// use armature_mcp::{ApiTokenAuth, McpAuthConfig, McpConfig};
///
/// let config = McpConfig::new(McpAuthConfig::api_token(
///     ApiTokenAuth::new().add_token_with_scopes("token", ["mcp:read"]),
/// ))
/// .with_server_info("my-app", "1.0.0")
/// .with_allowed_hosts(["mcp.example.com"])
/// .with_allowed_origins(["https://app.example.com"]);
/// # let _ = config;
/// ```
#[derive(Clone)]
pub struct McpConfig {
    /// Server name
    pub server_name: String,
    /// Server version
    pub server_version: String,
    /// Enable tools capability
    pub enable_tools: bool,
    /// Enable resources capability
    pub enable_resources: bool,
    /// Enable prompts capability
    pub enable_prompts: bool,
    /// Authentication configuration
    pub auth: McpAuthConfig,
    /// Exact `Origin` values (`scheme://host[:port]`) browsers may call from.
    pub allowed_origins: Vec<String>,
    /// Host names accepted in the `Host` header (`None` = any host).
    pub allowed_hosts: Option<Vec<String>>,
    /// RFC 9728 protected-resource metadata. When set it is served at
    /// `/.well-known/oauth-protected-resource` and advertised in the
    /// `WWW-Authenticate` header of `401` responses.
    pub resource_metadata: Option<ProtectedResourceMetadata>,
}

impl std::fmt::Debug for McpConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpConfig")
            .field("server_name", &self.server_name)
            .field("server_version", &self.server_version)
            .field("enable_tools", &self.enable_tools)
            .field("enable_resources", &self.enable_resources)
            .field("enable_prompts", &self.enable_prompts)
            .field("auth", &self.auth)
            .field("allowed_origins", &self.allowed_origins)
            .field("allowed_hosts", &self.allowed_hosts)
            .field("resource_metadata", &self.resource_metadata)
            .finish()
    }
}

impl McpConfig {
    /// Create a configuration with the given (required) authentication.
    pub fn new(auth: McpAuthConfig) -> Self {
        Self {
            server_name: "armature-mcp".to_string(),
            server_version: env!("CARGO_PKG_VERSION").to_string(),
            enable_tools: true,
            enable_resources: true,
            enable_prompts: false,
            auth,
            allowed_origins: Vec::new(),
            allowed_hosts: Some(
                DEFAULT_ALLOWED_HOSTS
                    .iter()
                    .map(|h| h.to_string())
                    .collect(),
            ),
            resource_metadata: None,
        }
    }

    /// Set the server name and version reported by `initialize`.
    pub fn with_server_info(mut self, name: impl Into<String>, version: impl Into<String>) -> Self {
        self.server_name = name.into();
        self.server_version = version.into();
        self
    }

    pub fn with_tools(mut self, enabled: bool) -> Self {
        self.enable_tools = enabled;
        self
    }

    pub fn with_resources(mut self, enabled: bool) -> Self {
        self.enable_resources = enabled;
        self
    }

    pub fn with_prompts(mut self, enabled: bool) -> Self {
        self.enable_prompts = enabled;
        self
    }

    /// Configure authentication for MCP access
    pub fn with_auth(mut self, auth: McpAuthConfig) -> Self {
        self.auth = auth;
        self
    }

    /// Advertise OAuth protected-resource metadata (RFC 9728): served
    /// unauthenticated at `/.well-known/oauth-protected-resource` and linked
    /// from the `WWW-Authenticate` header of `401` responses.
    pub fn with_resource_metadata(mut self, meta: ProtectedResourceMetadata) -> Self {
        self.resource_metadata = Some(meta);
        self
    }

    /// The configured protected-resource metadata, if any.
    pub fn resource_metadata(&self) -> Option<&ProtectedResourceMetadata> {
        self.resource_metadata.as_ref()
    }

    /// URL of the protected-resource metadata document:
    /// `{origin}/.well-known/oauth-protected-resource{path}`.
    pub fn resource_metadata_url(&self) -> Option<String> {
        self.resource_metadata
            .as_ref()
            .map(ProtectedResourceMetadata::well_known_url)
    }

    /// Browser origins (`scheme://host[:port]`, exact match) allowed to call
    /// the endpoint. Replaces the current list.
    pub fn with_allowed_origins<I, S>(mut self, origins: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_origins = origins
            .into_iter()
            .map(|o| o.into().trim_end_matches('/').to_ascii_lowercase())
            .collect();
        self
    }

    /// Host names (no port) accepted in the `Host` header. Replaces the
    /// default loopback list.
    pub fn with_allowed_hosts<I, S>(mut self, hosts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.allowed_hosts = Some(
            hosts
                .into_iter()
                .map(|h| {
                    h.into()
                        .trim_start_matches('[')
                        .trim_end_matches(']')
                        .to_ascii_lowercase()
                })
                .collect(),
        );
        self
    }

    /// Accept any `Host` header. Only for deployments where a reverse proxy
    /// already validates `Host`; this removes the DNS-rebinding defence.
    pub fn allow_any_host(mut self) -> Self {
        tracing::warn!("MCP Host-header validation disabled (allow_any_host)");
        self.allowed_hosts = None;
        self
    }

    /// Whether a request's `Origin` header value (if any) is allowed.
    pub fn origin_allowed(&self, origin: Option<&str>) -> bool {
        match origin {
            None => true,
            Some(origin) => {
                let origin = origin.trim().trim_end_matches('/').to_ascii_lowercase();
                self.allowed_origins.contains(&origin)
            }
        }
    }

    /// Whether a request's `Host` header value (if any) is allowed. A missing
    /// `Host` cannot come from a browser and is allowed.
    pub fn host_allowed(&self, host: Option<&str>) -> bool {
        let (Some(allowed), Some(host)) = (&self.allowed_hosts, host) else {
            return true;
        };
        let Some(name) = host_name(host) else {
            return false;
        };
        allowed.contains(&name)
    }
}

/// Extract the lower-cased host name (without port or IPv6 brackets) from a
/// `Host` header value. `None` when it is malformed.
fn host_name(host: &str) -> Option<String> {
    let host = host.trim();
    let name = if let Some(rest) = host.strip_prefix('[') {
        let (name, after) = rest.split_once(']')?;
        if !(after.is_empty() || after.strip_prefix(':').is_some_and(is_port)) {
            return None;
        }
        name
    } else {
        match host.rsplit_once(':') {
            Some((name, port)) if is_port(port) && !name.contains(':') => name,
            Some(_) => return None,
            None => host,
        }
    };
    if name.is_empty() {
        return None;
    }
    Some(name.to_ascii_lowercase())
}

fn is_port(s: &str) -> bool {
    !s.is_empty() && s.len() <= 5 && s.bytes().all(|b| b.is_ascii_digit())
}

/// MCP service that handles protocol requests
pub struct McpService {
    config: McpConfig,
    tool_registry: McpToolRegistry,
    resource_registry: McpResourceRegistry,
    prompt_registry: McpPromptRegistry,
    /// Dynamically-registered prompt providers, plugged in alongside the
    /// compile-time `register_mcp_prompt!` inventory via
    /// [`McpService::with_prompt_provider`].
    prompt_providers: Vec<Arc<dyn McpPromptProvider>>,
    /// Lazily-computed, merged & sorted cache of prompt definitions
    /// (registry and providers together, registry-precedence deduped by name).
    merged_prompts_cache: OnceLock<Vec<PromptDefinition>>,
    /// Dynamically-registered tool providers, plugged in alongside the
    /// compile-time `#[mcp]` inventory via [`McpService::with_tool_provider`].
    tool_providers: Vec<Arc<dyn McpToolProvider>>,
    /// Dynamically-registered resource providers, plugged in alongside the
    /// compile-time `#[mcp]` inventory via [`McpService::with_resource_provider`].
    resource_providers: Vec<Arc<dyn McpResourceProvider>>,
    /// Lazily-computed, merged & sorted cache of tool definitions (registry
    /// and providers together, registry-precedence deduped by name). Built
    /// once on first `tools/list` call since providers are registered
    /// before serving and never mutated afterward.
    merged_tools_cache: OnceLock<Vec<ToolDefinition>>,
    /// Lazily-computed, merged & sorted cache of resource definitions
    /// (registry and providers together, registry-precedence deduped by uri).
    merged_resources_cache: OnceLock<Vec<ResourceDefinition>>,
    /// Lazily-computed, merged & sorted cache of resource templates
    merged_templates_cache: OnceLock<Vec<ResourceTemplateDefinition>>,
}

/// Try a sequence of provider calls (each an expression awaiting a provider,
/// e.g. `provider.call_tool(...)` / `provider.read_resource(...)`) after the
/// primary lookup (inventory registry) reported "not found". Evaluates to
/// the first `Ok`, or the first non-"not found" `Err` (short-circuiting), or
/// — if every provider also reports "not found" — the initial "not found"
/// error (updated to the most recent provider's own "not found" error as
/// the loop progresses).
///
/// Shared by `McpService::handle_tools_call` and
/// `McpService::handle_resources_read`, which previously duplicated this
/// fallback-dispatch loop verbatim. A macro (rather than a generic async
/// fn) avoids the two call sites' provider-future types acquiring an
/// over-narrow inferred lifetime that trips higher-ranked-trait-bound
/// checks elsewhere in the crate (observed as spurious "implementation of
/// `FnOnce`/`Send` is not general enough" errors at unrelated call sites).
macro_rules! dispatch_with_fallback {
    ($initial_err:expr, $providers:expr, |$p:ident| $call:expr, $is_not_found:pat) => {{
        let mut last_err = $initial_err;
        let mut found = None;

        for $p in $providers {
            match $call.await {
                Ok(v) => {
                    found = Some(Ok(v));
                    break;
                }
                Err(e @ $is_not_found) => {
                    last_err = e;
                }
                Err(e) => {
                    found = Some(Err(e));
                    break;
                }
            }
        }

        match found {
            Some(result) => result,
            None => Err(last_err),
        }
    }};
}

impl McpService {
    /// Create a new MCP service. Authentication is part of `config` and has
    /// no default.
    pub fn with_config(config: McpConfig) -> Self {
        Self {
            config,
            tool_registry: McpToolRegistry::new(),
            resource_registry: McpResourceRegistry::new(),
            prompt_registry: McpPromptRegistry::new(),
            tool_providers: Vec::new(),
            resource_providers: Vec::new(),
            prompt_providers: Vec::new(),
            merged_tools_cache: OnceLock::new(),
            merged_resources_cache: OnceLock::new(),
            merged_templates_cache: OnceLock::new(),
            merged_prompts_cache: OnceLock::new(),
        }
    }

    /// Register a dynamic tool provider. Providers are consulted by
    /// `tools/list` (merged with the compile-time inventory, registry names
    /// taking precedence) and by `tools/call` (tried in registration order
    /// after the inventory registry reports no match).
    pub fn with_tool_provider(mut self, provider: Arc<dyn McpToolProvider>) -> Self {
        self.tool_providers.push(provider);
        self
    }

    /// Register a dynamic resource provider. Providers are consulted by
    /// `resources/list` (merged with the compile-time inventory, registry
    /// URIs taking precedence) and by `resources/read` (tried in
    /// registration order after the inventory registry reports no match).
    pub fn with_resource_provider(mut self, provider: Arc<dyn McpResourceProvider>) -> Self {
        self.resource_providers.push(provider);
        self
    }

    /// Register a dynamic prompt provider. Providers are consulted by
    /// `prompts/list` (merged with the compile-time inventory, registry
    /// names taking precedence) and by `prompts/get` (tried in registration
    /// order after the inventory registry reports no match).
    pub fn with_prompt_provider(mut self, provider: Arc<dyn McpPromptProvider>) -> Self {
        self.prompt_providers.push(provider);
        self
    }

    /// Handle a JSON-RPC request.
    ///
    /// Returns `None` when the request is a *notification* — a request
    /// carrying no `id`. JSON-RPC 2.0 §4.1 forbids the server from replying
    /// to one, so the method is still dispatched for its side effects but
    /// neither its result nor any error it produced is sent back. Callers
    /// must emit an empty response body in that case (the HTTP controller
    /// answers `202 Accepted`).
    ///
    /// An authentication failure is reported as a JSON-RPC error here; use
    /// [`Self::handle_request_checked`] to receive it as
    /// [`McpError::Unauthorized`] instead (e.g. to answer HTTP `401`).
    pub async fn handle_request(
        &self,
        request: JsonRpcRequest,
        headers: &HashMap<String, String>,
    ) -> Option<JsonRpcResponse> {
        let id = request.id.clone();
        match self.handle_request_checked(request, headers).await {
            Ok(response) => response,
            Err(e) => {
                id.as_ref()?;
                Some(JsonRpcResponse::error(
                    id,
                    JsonRpcError::new(e.to_error_code(), e.to_string()),
                ))
            }
        }
    }

    /// Like [`Self::handle_request`], but returns `Err(McpError::Unauthorized)`
    /// when authentication fails (or `Err(McpError::InsufficientScope)` /
    /// `Err(McpError::Forbidden)` when a valid credential lacks a scope the
    /// authentication step requires; a notification whose authentication
    /// fails for a non-credential reason also returns an `Err`, since
    /// nothing was dispatched), before
    /// anything is dispatched (notifications included). All other errors stay
    /// JSON-RPC error responses. Per-tool/resource/prompt scope checks are
    /// *not* part of this: they remain JSON-RPC `-32003` errors.
    pub async fn handle_request_checked(
        &self,
        request: JsonRpcRequest,
        headers: &HashMap<String, String>,
    ) -> Result<Option<JsonRpcResponse>> {
        let id = request.id.clone();

        // Authenticate once, with the method name, before any dispatch.
        let outcome = match authenticate(&self.config.auth, headers, &request.method).await {
            // Authentication-step failures (no/invalid credentials, or a valid
            // credential lacking a required scope) surface to the transport.
            Err(
                e @ (McpError::Unauthorized(_)
                | McpError::Forbidden(_)
                | McpError::InsufficientScope(_)),
            ) => return Err(e),
            // Any other authentication failure is an internal problem: log the
            // detail, answer generically (never leak endpoint URLs or errors).
            Err(e) => {
                tracing::error!(error = %e, "MCP authentication failed internally");
                if id.is_none() {
                    // A notification gets no JSON-RPC reply, but nothing was
                    // dispatched, so the transport must not report it
                    // accepted: surface the failure (HTTP 503).
                    return Err(McpError::Internal(
                        "Authentication service unavailable".to_string(),
                    ));
                }
                return Ok(Some(JsonRpcResponse::error(
                    id,
                    JsonRpcError::new(-32603, "Authentication service unavailable"),
                )));
            }
            Ok(ctx) => {
                self.dispatch_method(&request.method, request.params, &ctx)
                    .await
            }
        };

        // Dispatch happens first (side effects still apply), the reply is
        // then suppressed for notifications.
        if id.is_none() {
            return Ok(None);
        }

        Ok(Some(match outcome {
            Ok(result) => JsonRpcResponse::success(id, result),
            Err(e) => {
                JsonRpcResponse::error(id, JsonRpcError::new(e.to_error_code(), e.to_string()))
            }
        }))
    }

    /// Handle a raw JSON request body with headers, returning the serialized
    /// JSON-RPC response, or `None` if the request was a notification and
    /// therefore must not be answered.
    ///
    /// Parses directly out of the caller's byte buffer, so an HTTP handler
    /// need not copy the request body first. An authentication failure is
    /// encoded as a JSON-RPC error body; see [`Self::handle_bytes_checked`]
    /// to receive it as [`McpError::Unauthorized`].
    pub async fn handle_bytes(
        &self,
        body: &[u8],
        headers: &HashMap<String, String>,
    ) -> Option<String> {
        // Route through `handle_request` (not the checked variant) so an
        // authentication failure keeps the request's own `id` and a failing
        // notification stays unanswered (JSON-RPC 2.0 §4.1).
        let response = match parse_body(body) {
            Ok(req) => self.handle_request(req, headers).await?,
            Err(response) => *response,
        };
        Some(encode_response(response))
    }

    /// Like [`Self::handle_bytes`], but surfaces authentication-step failures
    /// as errors, **before** any dispatch (notifications included), so the
    /// transport can answer with an HTTP status:
    ///
    /// - `Err(McpError::Unauthorized)` — no or invalid credentials (`401`);
    /// - `Err(McpError::InsufficientScope)` — a valid credential lacking
    ///   scopes the authentication step requires (`403`,
    ///   `insufficient_scope`); a `Custom` authenticator may return
    ///   `Err(McpError::Forbidden)` for the same effect.
    ///
    /// Per-tool/resource/prompt scope denials are not errors here; they stay
    /// JSON-RPC `-32003` responses.
    pub async fn handle_bytes_checked(
        &self,
        body: &[u8],
        headers: &HashMap<String, String>,
    ) -> Result<Option<String>> {
        self.handle_parsed_checked(parse_body(body), headers).await
    }

    /// [`Self::handle_bytes_checked`] for a body the transport already ran
    /// through `parse_body` (so it is not parsed twice).
    pub(crate) async fn handle_parsed_checked(
        &self,
        parsed: std::result::Result<JsonRpcRequest, Box<JsonRpcResponse>>,
        headers: &HashMap<String, String>,
    ) -> Result<Option<String>> {
        let response = match parsed {
            Ok(req) => match self.handle_request_checked(req, headers).await? {
                Some(response) => response,
                None => return Ok(None),
            },
            Err(response) => *response,
        };

        Ok(Some(encode_response(response)))
    }

    /// Handle a raw JSON request string with headers. See [`Self::handle_bytes`]
    /// for the `None` (notification) case.
    pub async fn handle_json(
        &self,
        json: &str,
        headers: &HashMap<String, String>,
    ) -> Option<String> {
        self.handle_bytes(json.as_bytes(), headers).await
    }

    /// Dispatch a method call to the appropriate handler
    async fn dispatch_method(
        &self,
        method: &str,
        params: Option<Value>,
        auth_context: &McpAuthContext,
    ) -> Result<Value> {
        // Authentication already happened; tools / resources / prompts are
        // authorized against `auth_context` as they are dispatched.
        match method {
            "initialize" => self.handle_initialize(params),
            "tools/list" => self.handle_tools_list(params, auth_context),
            "tools/call" => self.handle_tools_call(params, auth_context).await,
            "resources/list" => self.handle_resources_list(params, auth_context),
            "resources/templates/list" => self.handle_templates_list(params, auth_context),
            "resources/read" => self.handle_resources_read(params, auth_context).await,
            "prompts/list" => self.handle_prompts_list(params, auth_context),
            "prompts/get" => self.handle_prompts_get(params, auth_context).await,
            "ping" => Ok(serde_json::json!({})),
            // Handshake/lifecycle notifications every MCP client sends. They
            // carry no `id`, so `handle_request` discards this result; the
            // arm exists so they are not mistaken for unknown methods.
            "notifications/initialized" | "notifications/cancelled" => Ok(serde_json::json!({})),
            _ => Err(McpError::MethodNotFound(method.to_string())),
        }
    }

    /// Get the authentication context for a request (for custom handling)
    pub async fn authenticate(
        &self,
        headers: &HashMap<String, String>,
        method: &str,
    ) -> Result<McpAuthContext> {
        authenticate(&self.config.auth, headers, method).await
    }

    /// Handle initialize request
    fn handle_initialize(&self, params: Option<Value>) -> Result<Value> {
        let mut capabilities = ServerCapabilities::default();

        if self.config.enable_tools {
            capabilities.tools = Some(ToolsCapability {
                list_changed: false,
            });
        }

        if self.config.enable_resources {
            capabilities.resources = Some(ResourcesCapability {
                subscribe: false,
                list_changed: false,
            });
        }

        if self.config.enable_prompts {
            capabilities.prompts = Some(PromptsCapability {
                list_changed: false,
            });
        }

        // Echo the client's version when supported; otherwise offer our newest
        // and let the client decide whether to continue.
        let protocol_version = params
            .as_ref()
            .and_then(|p| p.get("protocolVersion"))
            .and_then(Value::as_str)
            .filter(|v| SUPPORTED_PROTOCOL_VERSIONS.contains(v))
            .unwrap_or(MCP_PROTOCOL_VERSION)
            .to_string();

        let result = InitializeResult {
            protocol_version,
            capabilities,
            server_info: ServerInfo {
                name: self.config.server_name.clone(),
                version: self.config.server_version.clone(),
            },
        };

        serde_json::to_value(result).map_err(McpError::from)
    }

    /// Handle tools/list request
    fn handle_tools_list(&self, params: Option<Value>, auth: &McpAuthContext) -> Result<Value> {
        let cursor = parse_list_cursor(params)?;

        // Filter to what the caller may use *before* paginating, so pages
        // never contain (or count) hidden entries.
        let visible = self.visible_tools(auth);
        let (page, next_cursor) = paginate_by(&visible, cursor.as_deref(), LIST_PAGE_SIZE, |t| {
            t.name.as_str()
        });
        let tools: Vec<ToolDefinition> = page.into_iter().cloned().collect();

        let result = ToolsListResult { tools, next_cursor };

        serde_json::to_value(result).map_err(McpError::from)
    }

    /// Build (or fetch the cached) merged, name-sorted, deduped list of tool
    /// definitions from the inventory registry plus all registered
    /// providers. Registry entries take precedence over provider entries
    /// with the same name.
    fn merged_tools(&self) -> &[ToolDefinition] {
        self.merged_tools_cache.get_or_init(|| {
            merge_dedup_sorted(
                self.tool_registry.list_tools(),
                self.tool_providers.iter().flat_map(|p| p.tools()),
                |t| t.name.as_str(),
            )
        })
    }

    /// Handle tools/call request
    async fn handle_tools_call(
        &self,
        params: Option<Value>,
        auth: &McpAuthContext,
    ) -> Result<Value> {
        let params: ToolCallParams = params
            .ok_or_else(|| McpError::InvalidParams("Missing params".to_string()))
            .and_then(|v| {
                serde_json::from_value(v).map_err(|e| McpError::InvalidParams(e.to_string()))
            })?;
        self.config.auth.authorize_tool(auth, &params.name)?;

        let result = auth
            .scope(async {
                match self
                    .tool_registry
                    .call_tool(&params.name, params.arguments.clone())
                    .await
                {
                    Err(McpError::ToolNotFound(_)) => {
                        dispatch_with_fallback!(
                            McpError::ToolNotFound(params.name.clone()),
                            &self.tool_providers,
                            |p| p.call_tool(auth, &params.name, params.arguments.clone()),
                            McpError::ToolNotFound(_)
                        )
                    }
                    other => other,
                }
            })
            .await?;

        serde_json::to_value(result).map_err(McpError::from)
    }

    /// Handle resources/list request
    fn handle_resources_list(&self, params: Option<Value>, auth: &McpAuthContext) -> Result<Value> {
        let cursor = parse_list_cursor(params)?;

        // Filter to what the caller may use *before* paginating, so pages
        // never contain (or count) hidden entries.
        let visible = self.visible_resources(auth);
        let (page, next_cursor) = paginate_by(&visible, cursor.as_deref(), LIST_PAGE_SIZE, |r| {
            r.uri.as_str()
        });
        let resources: Vec<ResourceDefinition> = page.into_iter().cloned().collect();

        let result = ResourcesListResult {
            resources,
            next_cursor,
        };

        serde_json::to_value(result).map_err(McpError::from)
    }

    /// Build (or fetch the cached) merged, uri-sorted, deduped list of
    /// resource definitions from the inventory registry plus all registered
    /// providers. Registry entries take precedence over provider entries
    /// with the same uri.
    fn merged_resources(&self) -> &[ResourceDefinition] {
        self.merged_resources_cache.get_or_init(|| {
            merge_dedup_sorted(
                self.resource_registry.list_resources(),
                self.resource_providers.iter().flat_map(|p| p.resources()),
                |r| r.uri.as_str(),
            )
        })
    }

    /// Handle resources/templates/list request
    fn handle_templates_list(&self, params: Option<Value>, auth: &McpAuthContext) -> Result<Value> {
        let cursor = parse_list_cursor(params)?;

        let visible: Vec<&ResourceTemplateDefinition> = self
            .merged_templates()
            .iter()
            .filter(|t| self.config.auth.permits_resource(auth, &t.uri_template))
            .collect();
        let (page, next_cursor) = paginate_by(&visible, cursor.as_deref(), LIST_PAGE_SIZE, |t| {
            t.uri_template.as_str()
        });
        let resource_templates: Vec<ResourceTemplateDefinition> =
            page.into_iter().cloned().collect();

        let result = ResourceTemplatesListResult {
            resource_templates,
            next_cursor,
        };

        serde_json::to_value(result).map_err(McpError::from)
    }

    /// Build (or fetch the cached) merged, sorted, deduped list of resource
    /// templates from all providers (first registered wins on collision).
    fn merged_templates(&self) -> &[ResourceTemplateDefinition] {
        self.merged_templates_cache.get_or_init(|| {
            merge_dedup_sorted(
                Vec::new(),
                self.resource_providers
                    .iter()
                    .flat_map(|p| p.resource_templates()),
                |t| t.uri_template.as_str(),
            )
        })
    }

    /// Handle resources/read request
    async fn handle_resources_read(
        &self,
        params: Option<Value>,
        auth: &McpAuthContext,
    ) -> Result<Value> {
        let params: ResourceReadParams = params
            .ok_or_else(|| McpError::InvalidParams("Missing params".to_string()))
            .and_then(|v| {
                serde_json::from_value(v).map_err(|e| McpError::InvalidParams(e.to_string()))
            })?;
        self.config.auth.authorize_resource(auth, &params.uri)?;

        let content = auth
            .scope(async {
                match self.resource_registry.read_resource(&params.uri).await {
                    Err(McpError::ResourceNotFound(_)) => {
                        dispatch_with_fallback!(
                            McpError::ResourceNotFound(params.uri.clone()),
                            &self.resource_providers,
                            |p| p.read_resource(auth, &params.uri),
                            McpError::ResourceNotFound(_)
                        )
                    }
                    other => other,
                }
            })
            .await?;

        let result = ResourceReadResult {
            contents: vec![content],
        };

        serde_json::to_value(result).map_err(McpError::from)
    }

    /// Handle prompts/list request
    fn handle_prompts_list(&self, params: Option<Value>, auth: &McpAuthContext) -> Result<Value> {
        let cursor = parse_list_cursor(params)?;

        // Filter to what the caller may use *before* paginating, so pages
        // never contain (or count) hidden entries.
        let visible = self.visible_prompts(auth);
        let (page, next_cursor) = paginate_by(&visible, cursor.as_deref(), LIST_PAGE_SIZE, |p| {
            p.name.as_str()
        });
        let prompts: Vec<PromptDefinition> = page.into_iter().cloned().collect();

        let result = PromptsListResult {
            prompts,
            next_cursor,
        };

        serde_json::to_value(result).map_err(McpError::from)
    }

    /// Build (or fetch the cached) merged, name-sorted, deduped list of
    /// prompt definitions from the inventory registry plus all registered
    /// providers. Registry entries take precedence over provider entries
    /// with the same name.
    fn merged_prompts(&self) -> &[PromptDefinition] {
        self.merged_prompts_cache.get_or_init(|| {
            merge_dedup_sorted(
                self.prompt_registry.list_prompts(),
                self.prompt_providers.iter().flat_map(|p| p.prompts()),
                |p| p.name.as_str(),
            )
        })
    }

    /// Handle prompts/get request
    async fn handle_prompts_get(
        &self,
        params: Option<Value>,
        auth: &McpAuthContext,
    ) -> Result<Value> {
        let params: PromptGetParams = params
            .ok_or_else(|| McpError::InvalidParams("Missing params".to_string()))
            .and_then(|v| {
                serde_json::from_value(v).map_err(|e| McpError::InvalidParams(e.to_string()))
            })?;
        self.config.auth.authorize_prompt(auth, &params.name)?;

        let result = auth
            .scope(async {
                match self
                    .prompt_registry
                    .get_prompt(&params.name, params.arguments.clone())
                    .await
                {
                    Err(McpError::PromptNotFound(_)) => {
                        dispatch_with_fallback!(
                            McpError::PromptNotFound(params.name.clone()),
                            &self.prompt_providers,
                            |p| p.get_prompt(auth, &params.name, params.arguments.clone()),
                            McpError::PromptNotFound(_)
                        )
                    }
                    other => other,
                }
            })
            .await?;

        serde_json::to_value(result).map_err(McpError::from)
    }

    /// Full, merged list of prompt definitions: the compile-time inventory
    /// registry plus every dynamically-registered provider, deduped by name
    /// (registry precedence) and sorted. Mirrors the `prompts/list` JSON-RPC
    /// view.
    ///
    /// Unfiltered: not for client-facing responses; use
    /// [`list_prompts_for`](Self::list_prompts_for) so callers only see what they may use.
    pub fn list_prompts(&self) -> Vec<PromptDefinition> {
        self.merged_prompts().to_vec()
    }

    /// Get the prompt registry
    pub fn prompts(&self) -> &McpPromptRegistry {
        &self.prompt_registry
    }

    /// Full, merged list of tool definitions: the compile-time inventory
    /// registry plus every dynamically-registered provider, deduped by name
    /// (registry precedence) and sorted. This is the SAME view served by the
    /// `tools/list` JSON-RPC method, so the HTTP `GET /mcp/tools` handler and
    /// `GET /mcp` info counts agree with it. Prefer this over
    /// `self.tools().list_tools()`, which sees only the registry.
    ///
    /// Unfiltered: not for client-facing responses; use
    /// [`list_tools_for`](Self::list_tools_for) so callers only see what they may use.
    pub fn list_tools(&self) -> Vec<ToolDefinition> {
        self.merged_tools().to_vec()
    }

    /// Full, merged list of resource definitions: the compile-time inventory
    /// registry plus every dynamically-registered provider, deduped by uri
    /// (registry precedence) and sorted. Mirrors the `resources/list`
    /// JSON-RPC view; used by the HTTP GET handlers.
    ///
    /// Unfiltered: not for client-facing responses; use
    /// [`list_resources_for`](Self::list_resources_for) so callers only see what they may use.
    pub fn list_resources(&self) -> Vec<ResourceDefinition> {
        self.merged_resources().to_vec()
    }

    /// [`list_tools`](Self::list_tools) restricted to the tools `auth` may call.
    pub fn list_tools_for(&self, auth: &McpAuthContext) -> Vec<ToolDefinition> {
        self.visible_tools(auth).into_iter().cloned().collect()
    }

    /// The merged tools `auth` may use, by reference (no cloning).
    fn visible_tools(&self, auth: &McpAuthContext) -> Vec<&ToolDefinition> {
        self.merged_tools()
            .iter()
            .filter(|t| self.config.auth.permits_tool(auth, &t.name))
            .collect()
    }

    /// [`list_resources`](Self::list_resources) restricted to the resources
    /// `auth` may read.
    pub fn list_resources_for(&self, auth: &McpAuthContext) -> Vec<ResourceDefinition> {
        self.visible_resources(auth).into_iter().cloned().collect()
    }

    /// The merged resources `auth` may use, by reference (no cloning).
    fn visible_resources(&self, auth: &McpAuthContext) -> Vec<&ResourceDefinition> {
        self.merged_resources()
            .iter()
            .filter(|r| self.config.auth.permits_resource(auth, &r.uri))
            .collect()
    }

    /// [`list_prompts`](Self::list_prompts) restricted to the prompts `auth`
    /// may get.
    pub fn list_prompts_for(&self, auth: &McpAuthContext) -> Vec<PromptDefinition> {
        self.visible_prompts(auth).into_iter().cloned().collect()
    }

    /// The merged prompts `auth` may use, by reference (no cloning).
    fn visible_prompts(&self, auth: &McpAuthContext) -> Vec<&PromptDefinition> {
        self.merged_prompts()
            .iter()
            .filter(|p| self.config.auth.permits_prompt(auth, &p.name))
            .collect()
    }

    /// Get the tool registry
    pub fn tools(&self) -> &McpToolRegistry {
        &self.tool_registry
    }

    /// Get the resource registry
    pub fn resources(&self) -> &McpResourceRegistry {
        &self.resource_registry
    }

    /// Get the configuration
    pub fn config(&self) -> &McpConfig {
        &self.config
    }
}

/// Serialize a JSON-RPC response, falling back to a hand-written internal
/// error object if serialization itself somehow fails (the response types
/// are plain data, so this is unreachable in practice — but it keeps the
/// serving path infallible).
fn encode_response(response: JsonRpcResponse) -> String {
    serde_json::to_string(&response).unwrap_or_else(|_| {
        r#"{"jsonrpc":"2.0","error":{"code":-32603,"message":"Internal error"}}"#.to_string()
    })
}

/// Parse the optional `cursor` field out of a `tools/list`/`resources/list`
/// request's params. Missing params (or a missing/null `cursor`) means
/// "start from the beginning".
fn parse_list_cursor(params: Option<Value>) -> Result<Option<String>> {
    match params {
        None => Ok(None),
        Some(value) => {
            let params: ListParams = serde_json::from_value(value)
                .map_err(|e| McpError::InvalidParams(e.to_string()))?;
            Ok(params.cursor)
        }
    }
}

/// Paginate a pre-sorted slice of items using opaque-cursor semantics:
/// `cursor` is the key of the last item on the previous page (or `None`
/// to start from the beginning), and the returned `next_cursor` is the
/// key of the last item on this page if more items remain, or `None` on
/// the final page.
///
/// This is the single, shared cursor-pagination implementation for the
/// crate: `McpToolRegistry::list_tools_page` (tool.rs) and
/// `McpResourceRegistry::list_resources_page` (resource.rs) both delegate
/// to it (paging their pre-sorted key vectors, then mapping keys to
/// definitions), and [`McpService`] uses it directly here to page
/// already-merged tool/resource definitions.
pub(crate) fn paginate_by<T, K>(
    items: &[T],
    cursor: Option<&str>,
    limit: usize,
    key: K,
) -> (Vec<T>, Option<String>)
where
    T: Clone,
    K: Fn(&T) -> &str,
{
    let start = match cursor {
        Some(c) => items.partition_point(|item| key(item) <= c),
        None => 0,
    };

    let remaining = &items[start..];
    let take = remaining.len().min(limit.max(1));
    let page = &remaining[..take];

    let next_cursor = if take < remaining.len() {
        Some(key(&page[take - 1]).to_string())
    } else {
        None
    };

    (page.to_vec(), next_cursor)
}

/// Merge a "primary" collection (e.g. the compile-time inventory registry)
/// with a "secondary" collection (e.g. dynamically-registered providers),
/// deduplicating by `key` with primary entries taking precedence over
/// secondary entries that share a key, then sort the result by `key`.
///
/// Shared by `McpService::merged_tools` and `McpService::merged_resources`,
/// which previously duplicated this merge/dedup/sort logic verbatim for
/// `ToolDefinition`/`name` and `ResourceDefinition`/`uri` respectively.
fn merge_dedup_sorted<T>(
    primary: Vec<T>,
    secondary: impl IntoIterator<Item = T>,
    key: impl Fn(&T) -> &str,
) -> Vec<T> {
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut merged: Vec<T> = Vec::new();

    for item in primary {
        seen.insert(key(&item).to_string());
        merged.push(item);
    }

    for item in secondary {
        if seen.insert(key(&item).to_string()) {
            merged.push(item);
        }
    }

    merged.sort_by(|a, b| key(a).cmp(key(b)));
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_headers() -> HashMap<String, String> {
        HashMap::new()
    }

    fn test_service() -> McpService {
        McpService::with_config(McpConfig::new(McpAuthConfig::insecure_none()))
    }

    /// Unwrap the response to a request that carries an `id`. `None` is only
    /// legal for notifications, so it is a test failure everywhere else.
    fn expect_response(response: Option<JsonRpcResponse>) -> JsonRpcResponse {
        response.expect("a request carrying an id must produce a response")
    }

    /// Build a JSON-RPC notification: a request with no `id`.
    fn notification(method: &str) -> JsonRpcRequest {
        JsonRpcRequest {
            jsonrpc: "2.0".to_string(),
            id: None,
            method: method.to_string(),
            params: None,
        }
    }

    #[tokio::test]
    async fn test_handle_initialize() {
        let service = test_service();
        let request = JsonRpcRequest::new("initialize");

        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_none());
        assert!(response.result.is_some());

        let result: InitializeResult = serde_json::from_value(response.result.unwrap()).unwrap();
        assert_eq!(result.protocol_version, MCP_PROTOCOL_VERSION);
    }

    async fn initialize_version(params: Option<serde_json::Value>) -> String {
        let service = test_service();
        let mut request = JsonRpcRequest::new("initialize");
        request.params = params;
        let response = expect_response(service.handle_request(request, &empty_headers()).await);
        let result: InitializeResult = serde_json::from_value(response.result.unwrap()).unwrap();
        result.protocol_version
    }

    #[tokio::test]
    async fn initialize_echoes_supported_client_version() {
        let v =
            initialize_version(Some(serde_json::json!({"protocolVersion": "2025-03-26"}))).await;
        assert_eq!(v, "2025-03-26");
    }

    #[tokio::test]
    async fn initialize_unknown_version_gets_latest() {
        let v =
            initialize_version(Some(serde_json::json!({"protocolVersion": "2099-01-01"}))).await;
        assert_eq!(v, "2025-06-18");
        assert_eq!(MCP_PROTOCOL_VERSION, "2025-06-18");
    }

    #[tokio::test]
    async fn initialize_without_version_gets_latest() {
        assert_eq!(initialize_version(None).await, "2025-06-18");
        let v = initialize_version(Some(serde_json::json!({"protocolVersion": 5}))).await;
        assert_eq!(v, "2025-06-18");
    }

    #[tokio::test]
    async fn test_handle_ping() {
        let service = test_service();
        let request = JsonRpcRequest::new("ping");

        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_none());
    }

    #[tokio::test]
    async fn test_handle_tools_list() {
        let service = test_service();
        let request = JsonRpcRequest::new("tools/list");

        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_none());
        assert!(response.result.is_some());

        let result: ToolsListResult = serde_json::from_value(response.result.unwrap()).unwrap();
        // No inventory-registered tools in the unit test binary, so the
        // single (empty) page has no continuation.
        assert_eq!(result.next_cursor, None);
    }

    #[tokio::test]
    async fn test_handle_tools_list_with_cursor_param() {
        let service = test_service();
        let request = JsonRpcRequest::new("tools/list")
            .with_params(serde_json::json!({ "cursor": "some_tool_name" }));

        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_none());
        let result: ToolsListResult = serde_json::from_value(response.result.unwrap()).unwrap();
        assert_eq!(result.next_cursor, None);
    }

    #[tokio::test]
    async fn test_handle_resources_list_with_cursor_param() {
        let service = test_service();
        let request = JsonRpcRequest::new("resources/list")
            .with_params(serde_json::json!({ "cursor": "some_resource_uri" }));

        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_none());
        let result: ResourcesListResult = serde_json::from_value(response.result.unwrap()).unwrap();
        assert_eq!(result.next_cursor, None);
    }

    #[test]
    fn test_parse_list_cursor_none_when_no_params() {
        assert_eq!(parse_list_cursor(None).unwrap(), None);
    }

    #[test]
    fn test_parse_list_cursor_extracts_cursor() {
        let params = serde_json::json!({ "cursor": "abc" });
        assert_eq!(
            parse_list_cursor(Some(params)).unwrap(),
            Some("abc".to_string())
        );
    }

    #[test]
    fn test_parse_list_cursor_invalid_params_errors() {
        let params = serde_json::json!({ "cursor": 123 });
        assert!(parse_list_cursor(Some(params)).is_err());
    }

    #[tokio::test]
    async fn test_handle_unknown_method() {
        let service = test_service();
        let request = JsonRpcRequest::new("unknown/method");

        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_some());
        assert_eq!(response.error.unwrap().code, -32601);
    }

    #[tokio::test]
    async fn test_handle_json() {
        let service = test_service();
        let json = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;

        let response = service
            .handle_json(json, &empty_headers())
            .await
            .expect("a request carrying an id must produce a response");

        assert!(response.contains("result"));
    }

    #[tokio::test]
    async fn test_handle_invalid_json() {
        let service = test_service();
        let json = "not valid json";

        let response = service
            .handle_json(json, &empty_headers())
            .await
            .expect("a malformed payload still gets an error response");

        assert!(response.contains("error"));
        assert!(response.contains("-32700")); // Parse error
    }

    /// JSON-RPC 2.0 §4.1: the server MUST NOT reply to a notification (a
    /// request with no `id`). Every MCP client sends `notifications/initialized`
    /// right after `initialize`; before this fix it was answered with
    /// `-32601 Method not found`.
    #[tokio::test]
    async fn test_notification_produces_no_response_body() {
        let service = test_service();

        assert!(
            service
                .handle_request(notification("notifications/initialized"), &empty_headers())
                .await
                .is_none(),
            "a notification must not be answered"
        );

        let json = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
        assert_eq!(
            service.handle_json(json, &empty_headers()).await,
            None,
            "a notification must not produce a JSON-RPC body"
        );

        // Even a notification naming an unknown method stays silent — the
        // error must not be sent back either.
        let json = r#"{"jsonrpc":"2.0","method":"totally/unknown"}"#;
        assert_eq!(service.handle_json(json, &empty_headers()).await, None);
    }

    fn token_service() -> McpService {
        use crate::auth::ApiTokenAuth;
        McpService::with_config(McpConfig::new(
            McpAuthConfig::api_token(ApiTokenAuth::new().with_tokens(vec!["good"]))
                .allow_init_unauthenticated(false),
        ))
    }

    /// `handle_json` / `handle_bytes` keep their pre-401 contract: an auth
    /// failure on a notification is silent (JSON-RPC §4.1)...
    #[tokio::test]
    async fn handle_json_auth_failure_on_notification_is_none() {
        let service = token_service();
        let json = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
        assert_eq!(service.handle_json(json, &empty_headers()).await, None);
        // ...while the checked variant still reports it.
        assert!(matches!(
            service
                .handle_bytes_checked(json.as_bytes(), &empty_headers())
                .await,
            Err(McpError::Unauthorized(_))
        ));
    }

    /// ...and an auth failure on a request keeps that request's own id.
    #[tokio::test]
    async fn handle_json_auth_failure_keeps_request_id() {
        let service = token_service();
        let json = r#"{"jsonrpc":"2.0","id":7,"method":"tools/list"}"#;
        let body = service.handle_json(json, &empty_headers()).await.unwrap();
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["id"], 7);
        assert_eq!(v["error"]["code"], -32001);
    }

    /// The handshake notifications are recognised methods, so a client that
    /// (incorrectly) sends them with an `id` gets a result rather than
    /// `-32601`.
    #[tokio::test]
    async fn test_handshake_notifications_are_recognised_methods() {
        let service = test_service();

        for method in ["notifications/initialized", "notifications/cancelled"] {
            let response = expect_response(
                service
                    .handle_request(JsonRpcRequest::new(method), &empty_headers())
                    .await,
            );
            assert!(response.error.is_none(), "{method} should be recognised");
        }
    }

    /// Batches are documented as unsupported. The payload is valid JSON, so
    /// it must be reported as an invalid request, not a parse error.
    #[tokio::test]
    async fn test_batch_request_rejected_as_invalid_request() {
        let service = test_service();
        let json = r#"  [{"jsonrpc":"2.0","id":1,"method":"ping"}]"#;

        let response = service
            .handle_json(json, &empty_headers())
            .await
            .expect("a batch must still get an error response");

        assert!(response.contains("-32600"), "got: {response}");
        assert!(!response.contains("-32700"), "got: {response}");
    }

    struct EchoToolProvider;

    #[async_trait::async_trait]
    impl McpToolProvider for EchoToolProvider {
        fn tools(&self) -> Vec<ToolDefinition> {
            vec![ToolDefinition {
                name: "echo".to_string(),
                description: Some("Echoes back the input".to_string()),
                input_schema: serde_json::json!({"type": "object"}),
                title: None,
                annotations: None,
            }]
        }

        async fn call_tool(
            &self,
            _auth: &McpAuthContext,
            name: &str,
            arguments: Value,
        ) -> Result<ToolCallResult> {
            if name == "echo" {
                Ok(ToolCallResult::text(arguments.to_string()))
            } else {
                Err(McpError::ToolNotFound(name.to_string()))
            }
        }
    }

    struct EchoResourceProvider;

    #[async_trait::async_trait]
    impl McpResourceProvider for EchoResourceProvider {
        fn resources(&self) -> Vec<ResourceDefinition> {
            vec![ResourceDefinition {
                uri: "echo://resource".to_string(),
                name: "echo".to_string(),
                description: None,
                mime_type: None,
            }]
        }

        async fn read_resource(
            &self,
            _auth: &McpAuthContext,
            uri: &str,
        ) -> Result<ResourceContent> {
            if uri == "echo://resource" {
                Ok(ResourceContent::text(uri, "echoed content"))
            } else {
                Err(McpError::ResourceNotFound(uri.to_string()))
            }
        }
    }

    #[tokio::test]
    async fn test_tools_list_includes_registered_provider_tool() {
        let service = test_service().with_tool_provider(Arc::new(EchoToolProvider));
        let request = JsonRpcRequest::new("tools/list");

        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_none());
        let result: ToolsListResult = serde_json::from_value(response.result.unwrap()).unwrap();
        assert!(result.tools.iter().any(|t| t.name == "echo"));
    }

    #[tokio::test]
    async fn test_tools_call_dispatches_to_provider() {
        let service = test_service().with_tool_provider(Arc::new(EchoToolProvider));
        let request = JsonRpcRequest::new("tools/call")
            .with_params(serde_json::json!({ "name": "echo", "arguments": {"a": 1} }));

        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_none());
        let result: ToolCallResult = serde_json::from_value(response.result.unwrap()).unwrap();
        assert!(!result.is_error);
    }

    #[tokio::test]
    async fn test_tools_call_unknown_name_returns_tool_not_found_error() {
        let service = test_service().with_tool_provider(Arc::new(EchoToolProvider));
        let request = JsonRpcRequest::new("tools/call")
            .with_params(serde_json::json!({ "name": "does_not_exist", "arguments": {} }));

        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_some());
        assert_eq!(response.error.unwrap().code, -32002);
    }

    #[tokio::test]
    async fn test_resources_list_includes_registered_provider_resource() {
        let service = test_service().with_resource_provider(Arc::new(EchoResourceProvider));
        let request = JsonRpcRequest::new("resources/list");

        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_none());
        let result: ResourcesListResult = serde_json::from_value(response.result.unwrap()).unwrap();
        assert!(result.resources.iter().any(|r| r.uri == "echo://resource"));
    }

    struct ContactTemplateProvider;

    #[async_trait::async_trait]
    impl McpResourceProvider for ContactTemplateProvider {
        fn resources(&self) -> Vec<ResourceDefinition> {
            vec![]
        }

        fn resource_templates(&self) -> Vec<ResourceTemplateDefinition> {
            vec![
                ResourceTemplateDefinition {
                    uri_template: "crm://contacts/{id}".to_string(),
                    name: "contact".to_string(),
                    title: Some("Contact".to_string()),
                    description: None,
                    mime_type: Some("application/json".to_string()),
                },
                ResourceTemplateDefinition {
                    uri_template: "crm://accounts/{id}".to_string(),
                    name: "account".to_string(),
                    title: None,
                    description: None,
                    mime_type: None,
                },
            ]
        }

        async fn read_resource(
            &self,
            _auth: &McpAuthContext,
            uri: &str,
        ) -> Result<ResourceContent> {
            // Serve exact expansions only (the pattern providers should copy).
            if crate::auth::uri_template_matches("crm://contacts/{id}", uri) {
                Ok(ResourceContent::text(uri, "contact body"))
            } else {
                Err(McpError::ResourceNotFound(uri.to_string()))
            }
        }
    }

    #[tokio::test]
    async fn templates_list_returns_provider_templates() {
        let service = test_service()
            .with_resource_provider(Arc::new(EchoResourceProvider))
            .with_resource_provider(Arc::new(ContactTemplateProvider));

        let response = expect_response(
            service
                .handle_request(
                    JsonRpcRequest::new("resources/templates/list"),
                    &empty_headers(),
                )
                .await,
        );

        assert!(response.error.is_none());
        let value = response.result.unwrap();
        assert!(value.get("nextCursor").is_none());
        assert_eq!(
            value["resourceTemplates"][0]["uriTemplate"],
            "crm://accounts/{id}"
        );
        assert_eq!(
            value["resourceTemplates"][1]["uriTemplate"],
            "crm://contacts/{id}"
        );
        assert_eq!(
            value["resourceTemplates"][1]["mimeType"],
            "application/json"
        );
        assert_eq!(value["resourceTemplates"][1]["title"], "Contact");
        let result: ResourceTemplatesListResult = serde_json::from_value(value).unwrap();
        assert_eq!(result.resource_templates.len(), 2);
    }

    #[tokio::test]
    async fn templates_list_is_filtered_by_scope_and_anonymous_allowed() {
        use crate::auth::ApiTokenAuth;

        let auth = McpAuthConfig::api_token(
            ApiTokenAuth::new().add_token_with_scopes("reader", ["mcp:read"]),
        )
        .allow_list_unauthenticated(true)
        .require_resource_scopes("crm://contacts/{id}", ["crm:read"]);
        let service = McpService::with_config(McpConfig::new(auth))
            .with_resource_provider(Arc::new(ContactTemplateProvider));

        for headers in [bearer("reader"), empty_headers()] {
            let response = expect_response(
                service
                    .handle_request(JsonRpcRequest::new("resources/templates/list"), &headers)
                    .await,
            );
            let result: ResourceTemplatesListResult =
                serde_json::from_value(response.result.unwrap()).unwrap();
            let uris: Vec<_> = result
                .resource_templates
                .iter()
                .map(|t| t.uri_template.as_str())
                .collect();
            assert_eq!(uris, vec!["crm://accounts/{id}"]);
        }
    }

    #[tokio::test]
    async fn template_scope_protects_concrete_reads() {
        use crate::auth::ApiTokenAuth;

        let auth = McpAuthConfig::api_token(
            ApiTokenAuth::new()
                .add_token_with_scopes("reader", ["mcp:read"])
                .add_token_with_scopes("crm", ["crm:read"]),
        )
        .require_resource_scopes("crm://contacts/{id}", ["crm:read"]);
        let service = McpService::with_config(McpConfig::new(auth))
            .with_resource_provider(Arc::new(ContactTemplateProvider));
        let read = || {
            JsonRpcRequest::new("resources/read")
                .with_params(serde_json::json!({ "uri": "crm://contacts/123" }))
        };

        let denied = expect_response(service.handle_request(read(), &bearer("reader")).await);
        assert_eq!(denied.error.unwrap().code, -32003);

        let allowed = expect_response(service.handle_request(read(), &bearer("crm")).await);
        assert!(allowed.error.is_none());
    }

    #[tokio::test]
    async fn template_scope_fails_closed_on_non_expansions() {
        use crate::auth::ApiTokenAuth;

        let auth = McpAuthConfig::api_token(
            ApiTokenAuth::new()
                .add_token_with_scopes("reader", ["mcp:read"])
                .add_token_with_scopes("crm", ["crm:read"]),
        )
        .require_resource_scopes("crm://contacts/{id}", ["crm:read"]);
        let service = McpService::with_config(McpConfig::new(auth))
            .with_resource_provider(Arc::new(ContactTemplateProvider));
        let read = |uri: &str| {
            JsonRpcRequest::new("resources/read").with_params(serde_json::json!({ "uri": uri }))
        };

        for uri in [
            "crm://contacts/123/",
            "crm://contacts/1/x",
            "CRM://contacts/1",
        ] {
            let denied =
                expect_response(service.handle_request(read(uri), &bearer("reader")).await);
            assert_eq!(denied.error.unwrap().code, -32003, "{uri}");
            // With the scope the scope check passes; the strict provider
            // then declines the non-expansion itself.
            let allowed = expect_response(service.handle_request(read(uri), &bearer("crm")).await);
            assert_ne!(allowed.error.map(|e| e.code), Some(-32003), "{uri}");
        }
        let unrelated = expect_response(
            service
                .handle_request(read("crm://accounts/1"), &bearer("reader"))
                .await,
        );
        assert_ne!(unrelated.error.map(|e| e.code), Some(-32003));
    }

    #[tokio::test]
    async fn templates_list_dispatches_like_resources_list_when_resources_disabled() {
        // `resources/list` is not gated on `enable_resources` (the flag only
        // controls the advertised capability); templates match it.
        let service = McpService::with_config(
            McpConfig::new(McpAuthConfig::insecure_none()).with_resources(false),
        )
        .with_resource_provider(Arc::new(ContactTemplateProvider));
        for method in ["resources/list", "resources/templates/list"] {
            let response = expect_response(
                service
                    .handle_request(JsonRpcRequest::new(method), &empty_headers())
                    .await,
            );
            assert!(response.error.is_none(), "{method}");
        }
    }

    #[tokio::test]
    async fn templated_uri_read_reaches_provider() {
        let service = test_service().with_resource_provider(Arc::new(ContactTemplateProvider));
        let request = JsonRpcRequest::new("resources/read")
            .with_params(serde_json::json!({ "uri": "crm://contacts/123" }));

        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_none());
        let result: ResourceReadResult = serde_json::from_value(response.result.unwrap()).unwrap();
        assert_eq!(result.contents[0].uri, "crm://contacts/123");
    }

    #[tokio::test]
    async fn test_resources_read_dispatches_to_provider() {
        let service = test_service().with_resource_provider(Arc::new(EchoResourceProvider));
        let request = JsonRpcRequest::new("resources/read")
            .with_params(serde_json::json!({ "uri": "echo://resource" }));

        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_none());
        let result: ResourceReadResult = serde_json::from_value(response.result.unwrap()).unwrap();
        assert_eq!(result.contents[0].text.as_deref(), Some("echoed content"));
    }

    struct NamedEchoToolProvider {
        name: &'static str,
        reply: &'static str,
    }

    #[async_trait::async_trait]
    impl McpToolProvider for NamedEchoToolProvider {
        fn tools(&self) -> Vec<ToolDefinition> {
            vec![ToolDefinition {
                name: self.name.to_string(),
                description: Some(self.reply.to_string()),
                input_schema: serde_json::json!({"type": "object"}),
                title: None,
                annotations: None,
            }]
        }

        async fn call_tool(
            &self,
            _auth: &McpAuthContext,
            name: &str,
            _arguments: Value,
        ) -> Result<ToolCallResult> {
            if name == self.name {
                Ok(ToolCallResult::text(self.reply))
            } else {
                Err(McpError::ToolNotFound(name.to_string()))
            }
        }
    }

    struct NamedEchoResourceProvider {
        uri: &'static str,
        reply: &'static str,
    }

    #[async_trait::async_trait]
    impl McpResourceProvider for NamedEchoResourceProvider {
        fn resources(&self) -> Vec<ResourceDefinition> {
            vec![ResourceDefinition {
                uri: self.uri.to_string(),
                name: self.uri.to_string(),
                description: Some(self.reply.to_string()),
                mime_type: None,
            }]
        }

        async fn read_resource(
            &self,
            _auth: &McpAuthContext,
            uri: &str,
        ) -> Result<ResourceContent> {
            if uri == self.uri {
                Ok(ResourceContent::text(uri, self.reply))
            } else {
                Err(McpError::ResourceNotFound(uri.to_string()))
            }
        }
    }

    #[tokio::test]
    async fn test_tools_list_dedups_colliding_provider_names_first_registered_wins() {
        // Two providers both expose a tool named "shared". The merge/dedup
        // logic (`merge_dedup_sorted`) must keep exactly one entry for the
        // name, and — matching registry-vs-provider precedence — the
        // first-registered provider's definition wins over later ones.
        let service = test_service()
            .with_tool_provider(Arc::new(NamedEchoToolProvider {
                name: "shared",
                reply: "first",
            }))
            .with_tool_provider(Arc::new(NamedEchoToolProvider {
                name: "shared",
                reply: "second",
            }));

        let request = JsonRpcRequest::new("tools/list");
        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_none());
        let result: ToolsListResult = serde_json::from_value(response.result.unwrap()).unwrap();

        let matches: Vec<_> = result.tools.iter().filter(|t| t.name == "shared").collect();
        assert_eq!(matches.len(), 1, "expected exactly one deduped entry");
        assert_eq!(matches[0].description.as_deref(), Some("first"));
    }

    #[tokio::test]
    async fn test_resources_list_dedups_colliding_provider_uris_first_registered_wins() {
        // Symmetric to the tools case: two providers both expose a resource
        // at the same URI; the merged `resources/list` must contain exactly
        // one entry, with the first-registered provider's definition
        // winning.
        let service = test_service()
            .with_resource_provider(Arc::new(NamedEchoResourceProvider {
                uri: "shared://resource",
                reply: "first",
            }))
            .with_resource_provider(Arc::new(NamedEchoResourceProvider {
                uri: "shared://resource",
                reply: "second",
            }));

        let request = JsonRpcRequest::new("resources/list");
        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_none());
        let result: ResourcesListResult = serde_json::from_value(response.result.unwrap()).unwrap();

        let matches: Vec<_> = result
            .resources
            .iter()
            .filter(|r| r.uri == "shared://resource")
            .collect();
        assert_eq!(matches.len(), 1, "expected exactly one deduped entry");
        assert_eq!(matches[0].description.as_deref(), Some("first"));
    }

    struct GreetingPromptProvider;

    #[async_trait::async_trait]
    impl McpPromptProvider for GreetingPromptProvider {
        fn prompts(&self) -> Vec<PromptDefinition> {
            vec![PromptDefinition {
                name: "greeting".to_string(),
                description: Some("Greet someone".to_string()),
                arguments: vec![PromptArgument {
                    name: "who".to_string(),
                    description: None,
                    required: true,
                }],
            }]
        }

        async fn get_prompt(
            &self,
            _auth: &McpAuthContext,
            name: &str,
            arguments: Value,
        ) -> Result<PromptGetResult> {
            if name == "greeting" {
                let who = arguments
                    .get("who")
                    .and_then(|v| v.as_str())
                    .unwrap_or("world");
                Ok(PromptGetResult::text(format!("Hello, {who}!")))
            } else {
                Err(McpError::PromptNotFound(name.to_string()))
            }
        }
    }

    /// The `prompts` capability advertised by `initialize` must actually be
    /// servable: before this fix `prompts/list` and `prompts/get` had no
    /// dispatch arms at all and answered `-32601`.
    #[tokio::test]
    async fn test_prompts_list_and_get_are_served() {
        let service = test_service().with_prompt_provider(Arc::new(GreetingPromptProvider));

        let response = expect_response(
            service
                .handle_request(JsonRpcRequest::new("prompts/list"), &empty_headers())
                .await,
        );
        assert!(response.error.is_none());
        let listed: PromptsListResult = serde_json::from_value(response.result.unwrap()).unwrap();
        assert!(listed.prompts.iter().any(|p| p.name == "greeting"));

        let request = JsonRpcRequest::new("prompts/get")
            .with_params(serde_json::json!({ "name": "greeting", "arguments": {"who": "MCP"} }));
        let response = expect_response(service.handle_request(request, &empty_headers()).await);
        assert!(response.error.is_none());
        let got: PromptGetResult = serde_json::from_value(response.result.unwrap()).unwrap();
        assert_eq!(got.messages.len(), 1);
        assert_eq!(got.messages[0].role, PromptRole::User);
    }

    #[tokio::test]
    async fn test_prompts_get_unknown_name_returns_prompt_not_found_error() {
        let service = test_service().with_prompt_provider(Arc::new(GreetingPromptProvider));
        let request = JsonRpcRequest::new("prompts/get")
            .with_params(serde_json::json!({ "name": "does_not_exist" }));

        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_some());
        assert_eq!(response.error.unwrap().code, -32002);
    }

    /// `initialize` may only advertise `prompts` when the server can serve
    /// them; the flag drives that, and both list/get are wired up above.
    #[tokio::test]
    async fn test_initialize_advertises_prompts_only_when_enabled() {
        let disabled = test_service();
        let response = expect_response(
            disabled
                .handle_request(JsonRpcRequest::new("initialize"), &empty_headers())
                .await,
        );
        let result: InitializeResult = serde_json::from_value(response.result.unwrap()).unwrap();
        assert!(result.capabilities.prompts.is_none());

        let enabled = McpService::with_config(
            McpConfig::new(McpAuthConfig::insecure_none()).with_prompts(true),
        );
        let response = expect_response(
            enabled
                .handle_request(JsonRpcRequest::new("initialize"), &empty_headers())
                .await,
        );
        let result: InitializeResult = serde_json::from_value(response.result.unwrap()).unwrap();
        assert!(result.capabilities.prompts.is_some());
    }

    #[tokio::test]
    async fn test_resources_read_unknown_uri_returns_resource_not_found_error() {
        let service = test_service().with_resource_provider(Arc::new(EchoResourceProvider));
        let request = JsonRpcRequest::new("resources/read")
            .with_params(serde_json::json!({ "uri": "does://not-exist" }));

        let response = expect_response(service.handle_request(request, &empty_headers()).await);

        assert!(response.error.is_some());
        assert_eq!(response.error.unwrap().code, -32002);
    }

    /// H13: the auth context used to be discarded (`let _auth_context`), so
    /// per-item scopes could never be enforced. A token without the scope a
    /// tool / resource / prompt requires must be refused with -32003, and one
    /// holding it must get through.
    #[tokio::test]
    async fn scopes_enforced_on_tools_resources_prompts() {
        use crate::auth::ApiTokenAuth;

        let auth = McpAuthConfig::api_token(
            ApiTokenAuth::new()
                .add_token_with_scopes("reader", ["mcp:read"])
                .add_token_with_scopes("admin", ["mcp:read", "mcp:admin"]),
        )
        .require_tool_scopes("echo", ["mcp:admin"])
        .require_resource_scopes("echo://resource", ["mcp:admin"])
        .require_prompt_scopes("greeting", ["mcp:admin"]);
        let service = McpService::with_config(McpConfig::new(auth).with_prompts(true))
            .with_tool_provider(Arc::new(EchoToolProvider))
            .with_resource_provider(Arc::new(EchoResourceProvider))
            .with_prompt_provider(Arc::new(GreetingPromptProvider));

        let headers = |tok: &str| {
            let mut h = HashMap::new();
            h.insert("Authorization".to_string(), format!("Bearer {tok}"));
            h
        };
        let calls = [
            JsonRpcRequest::new("tools/call")
                .with_params(serde_json::json!({ "name": "echo", "arguments": {} })),
            JsonRpcRequest::new("resources/read")
                .with_params(serde_json::json!({ "uri": "echo://resource" })),
            JsonRpcRequest::new("prompts/get")
                .with_params(serde_json::json!({ "name": "greeting", "arguments": {"who": "x"} })),
        ];

        for call in calls {
            let denied = expect_response(
                service
                    .handle_request(call.clone(), &headers("reader"))
                    .await,
            );
            let err = denied.error.expect("reader must be refused");
            assert_eq!(err.code, -32003, "{}", call.method);

            let allowed = expect_response(
                service
                    .handle_request(call.clone(), &headers("admin"))
                    .await,
            );
            assert!(
                allowed.error.is_none(),
                "{}: {:?}",
                call.method,
                allowed.error
            );
        }
    }

    /// Providers receive the authenticated caller: each echoes `auth.subject`.
    struct SubjectEchoProvider;

    #[async_trait::async_trait]
    impl McpToolProvider for SubjectEchoProvider {
        fn tools(&self) -> Vec<ToolDefinition> {
            vec![ToolDefinition {
                name: "whoami".to_string(),
                description: None,
                input_schema: serde_json::json!({"type": "object"}),
                title: None,
                annotations: None,
            }]
        }

        async fn call_tool(
            &self,
            auth: &McpAuthContext,
            name: &str,
            _arguments: Value,
        ) -> Result<ToolCallResult> {
            if name == "whoami" {
                Ok(ToolCallResult::text(
                    auth.subject.clone().unwrap_or_else(|| "none".to_string()),
                ))
            } else {
                Err(McpError::ToolNotFound(name.to_string()))
            }
        }
    }

    #[async_trait::async_trait]
    impl McpResourceProvider for SubjectEchoProvider {
        fn resources(&self) -> Vec<ResourceDefinition> {
            vec![ResourceDefinition {
                uri: "who://am-i".to_string(),
                name: "whoami".to_string(),
                description: None,
                mime_type: None,
            }]
        }

        async fn read_resource(&self, auth: &McpAuthContext, uri: &str) -> Result<ResourceContent> {
            if uri == "who://am-i" {
                Ok(ResourceContent::text(
                    uri,
                    auth.subject.clone().unwrap_or_else(|| "none".to_string()),
                ))
            } else {
                Err(McpError::ResourceNotFound(uri.to_string()))
            }
        }
    }

    #[async_trait::async_trait]
    impl McpPromptProvider for SubjectEchoProvider {
        fn prompts(&self) -> Vec<PromptDefinition> {
            vec![PromptDefinition {
                name: "whoami".to_string(),
                description: None,
                arguments: vec![],
            }]
        }

        async fn get_prompt(
            &self,
            auth: &McpAuthContext,
            name: &str,
            _arguments: Value,
        ) -> Result<PromptGetResult> {
            if name == "whoami" {
                Ok(PromptGetResult::text(
                    auth.subject.clone().unwrap_or_else(|| "none".to_string()),
                ))
            } else {
                Err(McpError::PromptNotFound(name.to_string()))
            }
        }
    }

    fn subject_echo_service() -> McpService {
        use crate::auth::ApiTokenAuth;

        let auth = McpAuthConfig::api_token(ApiTokenAuth::new().with_tokens(["secret-token"]));
        let provider = Arc::new(SubjectEchoProvider);
        McpService::with_config(McpConfig::new(auth).with_prompts(true))
            .with_tool_provider(provider.clone())
            .with_resource_provider(provider.clone())
            .with_prompt_provider(provider)
    }

    fn bearer(token: &str) -> HashMap<String, String> {
        let mut h = HashMap::new();
        h.insert("Authorization".to_string(), format!("Bearer {token}"));
        h
    }

    async fn expected_subject(service: &McpService, token: &str) -> String {
        service
            .authenticate(&bearer(token), "tools/call")
            .await
            .expect("token must authenticate")
            .subject
            .expect("api-token context carries a subject")
    }

    #[tokio::test]
    async fn provider_receives_authenticated_subject() {
        let service = subject_echo_service();
        let subject = expected_subject(&service, "secret-token").await;
        let headers = bearer("secret-token");

        let response = expect_response(
            service
                .handle_request(
                    JsonRpcRequest::new("tools/call")
                        .with_params(serde_json::json!({ "name": "whoami", "arguments": {} })),
                    &headers,
                )
                .await,
        );
        let result: ToolCallResult = serde_json::from_value(response.result.unwrap()).unwrap();
        assert_eq!(
            serde_json::to_value(&result).unwrap()["content"][0]["text"],
            subject
        );
    }

    #[tokio::test]
    async fn resource_provider_receives_authenticated_subject() {
        let service = subject_echo_service();
        let subject = expected_subject(&service, "secret-token").await;

        let response = expect_response(
            service
                .handle_request(
                    JsonRpcRequest::new("resources/read")
                        .with_params(serde_json::json!({ "uri": "who://am-i" })),
                    &bearer("secret-token"),
                )
                .await,
        );
        assert_eq!(response.result.unwrap()["contents"][0]["text"], subject);
    }

    #[tokio::test]
    async fn prompt_provider_receives_authenticated_subject() {
        let service = subject_echo_service();
        let subject = expected_subject(&service, "secret-token").await;

        let response = expect_response(
            service
                .handle_request(
                    JsonRpcRequest::new("prompts/get")
                        .with_params(serde_json::json!({ "name": "whoami", "arguments": {} })),
                    &bearer("secret-token"),
                )
                .await,
        );
        assert_eq!(
            response.result.unwrap()["messages"][0]["content"]["text"],
            subject
        );
    }

    #[test]
    fn host_and_origin_validation() {
        let config = McpConfig::new(McpAuthConfig::insecure_none());
        // Host: loopback by default, port ignored, missing allowed.
        assert!(config.host_allowed(None));
        assert!(config.host_allowed(Some("localhost:3000")));
        assert!(config.host_allowed(Some("127.0.0.1")));
        assert!(config.host_allowed(Some("[::1]:8080")));
        assert!(!config.host_allowed(Some("evil.example:3000")));
        assert!(!config.host_allowed(Some("localhost.evil.example")));
        assert!(!config.host_allowed(Some("localhost:abc")));
        // Origin: absent allowed, any present origin refused by default.
        assert!(config.origin_allowed(None));
        assert!(!config.origin_allowed(Some("http://localhost:3000")));
        assert!(!config.origin_allowed(Some("null")));

        let config = config
            .with_allowed_hosts(["MCP.example.com"])
            .with_allowed_origins(["https://App.example.com/"]);
        assert!(config.host_allowed(Some("mcp.example.com:443")));
        assert!(!config.host_allowed(Some("localhost")));
        assert!(config.origin_allowed(Some("https://app.example.com")));
        assert!(!config.origin_allowed(Some("https://app.example.com.evil")));

        assert!(config.allow_any_host().host_allowed(Some("anything")));
    }

    // ---- listings show only what the caller may use ----

    /// A provider exposing a fixed set of tool names; calls succeed.
    struct NamedTools(Vec<String>);

    #[async_trait::async_trait]
    impl McpToolProvider for NamedTools {
        fn tools(&self) -> Vec<ToolDefinition> {
            self.0
                .iter()
                .map(|n| ToolDefinition {
                    name: n.clone(),
                    description: None,
                    input_schema: serde_json::json!({"type": "object"}),
                    title: None,
                    annotations: None,
                })
                .collect()
        }

        async fn call_tool(
            &self,
            _auth: &McpAuthContext,
            name: &str,
            _arguments: Value,
        ) -> Result<ToolCallResult> {
            Ok(ToolCallResult::text(name.to_string()))
        }
    }

    fn scoped_crm_service(names: &[&str]) -> McpService {
        use crate::auth::ApiTokenAuth;

        let auth = McpAuthConfig::api_token(
            ApiTokenAuth::new().add_token_with_scopes("reader", ["crm:read"]),
        )
        .require_tool_scopes("read_x", ["crm:read"])
        .require_tool_scopes("send_x", ["crm:send"]);
        McpService::with_config(McpConfig::new(auth)).with_tool_provider(Arc::new(NamedTools(
            names.iter().map(|n| n.to_string()).collect(),
        )))
    }

    async fn list_tool_names(
        service: &McpService,
        headers: &HashMap<String, String>,
        cursor: Option<&str>,
    ) -> (Vec<String>, Option<String>) {
        let mut request = JsonRpcRequest::new("tools/list");
        if let Some(c) = cursor {
            request = request.with_params(serde_json::json!({ "cursor": c }));
        }
        let response = expect_response(service.handle_request(request, headers).await);
        let result: ToolsListResult = serde_json::from_value(response.result.unwrap()).unwrap();
        (
            result.tools.into_iter().map(|t| t.name).collect(),
            result.next_cursor,
        )
    }

    #[tokio::test]
    async fn tools_list_hides_tools_without_scope() {
        let service = scoped_crm_service(&["read_x", "send_x"]);

        let (names, _) = list_tool_names(&service, &bearer("reader"), None).await;

        assert_eq!(names, vec!["read_x"]);
    }

    #[tokio::test]
    async fn forbidden_tool_call_is_jsonrpc_forbidden_not_401() {
        let service = scoped_crm_service(&["read_x", "send_x"]);
        let body = serde_json::json!({
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": { "name": "send_x", "arguments": {} }
        })
        .to_string();

        // `Ok(Some(_))` is an HTTP 200 body; an auth-step failure would be `Err`.
        let raw = service
            .handle_bytes_checked(body.as_bytes(), &bearer("reader"))
            .await
            .expect("per-tool denial must not be an HTTP-level error")
            .expect("a request with an id has a response");
        let response: Value = serde_json::from_str(&raw).unwrap();

        assert_eq!(response["error"]["code"], -32003);
    }

    #[tokio::test]
    async fn pagination_counts_only_visible_tools() {
        let mut names: Vec<String> = (0..150).map(|i| format!("a_visible_{i:03}")).collect();
        // Interleave hidden names through the sort order.
        names.extend((0..10).map(|i| format!("a_visible_{:03}_hidden", i * 15)));
        let hidden: std::collections::HashSet<String> = names
            .iter()
            .filter(|n| n.ends_with("_hidden"))
            .cloned()
            .collect();
        use crate::auth::ApiTokenAuth;
        let mut auth = McpAuthConfig::api_token(
            ApiTokenAuth::new().add_token_with_scopes("reader", ["crm:read"]),
        );
        for h in &hidden {
            auth = auth.require_tool_scopes(h.clone(), ["crm:send"]);
        }
        let service = McpService::with_config(McpConfig::new(auth))
            .with_tool_provider(Arc::new(NamedTools(names)));

        let (first, cursor) = list_tool_names(&service, &bearer("reader"), None).await;
        assert_eq!(first.len(), 100);
        let cursor = cursor.expect("150 visible tools need a second page");
        let (second, cursor) = list_tool_names(&service, &bearer("reader"), Some(&cursor)).await;
        assert_eq!(second.len(), 50);
        assert_eq!(cursor, None);
        assert!(first.iter().chain(&second).all(|n| !hidden.contains(n)));
    }

    #[tokio::test]
    async fn resources_and_prompts_lists_hide_unauthorized_entries() {
        use crate::auth::ApiTokenAuth;

        let auth = McpAuthConfig::api_token(
            ApiTokenAuth::new().add_token_with_scopes("reader", ["mcp:read"]),
        )
        .require_resource_scopes("echo://resource", ["mcp:admin"])
        .require_prompt_scopes("greeting", ["mcp:admin"]);
        let service = McpService::with_config(McpConfig::new(auth).with_prompts(true))
            .with_resource_provider(Arc::new(EchoResourceProvider))
            .with_prompt_provider(Arc::new(GreetingPromptProvider));

        let resources = expect_response(
            service
                .handle_request(JsonRpcRequest::new("resources/list"), &bearer("reader"))
                .await,
        );
        let resources: ResourcesListResult =
            serde_json::from_value(resources.result.unwrap()).unwrap();
        assert!(resources.resources.is_empty());

        let prompts = expect_response(
            service
                .handle_request(JsonRpcRequest::new("prompts/list"), &bearer("reader"))
                .await,
        );
        let prompts: PromptsListResult = serde_json::from_value(prompts.result.unwrap()).unwrap();
        assert!(prompts.prompts.is_empty());
    }

    /// An anonymous caller admitted by `allow_list_unauthenticated` has no
    /// scopes: scoped tools stay hidden, unscoped ones stay visible.
    #[tokio::test]
    async fn anonymous_list_is_filtered_by_scope() {
        use crate::auth::ApiTokenAuth;

        let auth = McpAuthConfig::api_token(ApiTokenAuth::new().with_tokens(["t"]))
            .allow_list_unauthenticated(true)
            .require_tool_scopes("send_x", ["crm:send"]);
        let service = McpService::with_config(McpConfig::new(auth)).with_tool_provider(Arc::new(
            NamedTools(vec!["open_x".to_string(), "send_x".to_string()]),
        ));

        let (names, _) = list_tool_names(&service, &empty_headers(), None).await;

        assert_eq!(names, vec!["open_x"]);
    }
}
