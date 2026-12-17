//! MCP Controller for HTTP endpoint
//!
//! Provides an auto-registering `/mcp` endpoint that handles MCP JSON-RPC requests
//! with configurable authentication.

use crate::auth::{McpAuthConfig, McpAuthContext};
use crate::error::McpError;
use crate::service::{McpConfig, McpService};
use armature_core::{Error, HttpRequest, HttpResponse};
use std::sync::Arc;

/// Whether the request's `Accept` header lists `text/event-stream`
/// (case-insensitive media-type match inside a comma-separated list).
fn accepts_event_stream(req: &HttpRequest) -> bool {
    req.headers.get("accept").is_some_and(|accept| {
        accept.split(',').any(|part| {
            part.split(';')
                .next()
                .is_some_and(|m| m.trim().eq_ignore_ascii_case("text/event-stream"))
        })
    })
}

/// MCP Controller that provides the `/mcp` HTTP endpoint
///
/// This controller handles JSON-RPC 2.0 requests for the Model Context Protocol,
/// enabling AI clients like Cursor and Claude to discover and invoke tools.
///
/// Every handler first validates the `Origin` and `Host` headers against the
/// [`McpConfig`] allowlists (DNS-rebinding protection, `403` on mismatch) and
/// then authenticates. There is no default controller: authentication must be
/// configured explicitly.
///
/// # Usage
///
/// ```
/// use armature_mcp::{ApiTokenAuth, McpAuthConfig, McpConfig, McpController};
///
/// let controller = McpController::with_config(McpConfig::new(McpAuthConfig::api_token(
///     ApiTokenAuth::new().add_token_with_scopes("secret-token", ["mcp:read"]),
/// )));
/// # let _ = controller;
/// ```
#[derive(Clone)]
pub struct McpController {
    service: Arc<McpService>,
}

impl From<McpService> for McpController {
    fn from(service: McpService) -> Self {
        Self::from_service(service)
    }
}

impl McpController {
    /// Create a new MCP controller
    pub fn with_config(config: McpConfig) -> Self {
        Self::from_service(McpService::with_config(config))
    }

    /// Create an MCP controller that serves an already-configured [`McpService`].
    ///
    /// Use this to mount runtime providers (which can hold application
    /// state) over HTTP: build the service, register providers with
    /// [`McpService::with_tool_provider`], [`McpService::with_resource_provider`]
    /// and [`McpService::with_prompt_provider`], then hand it to the controller.
    /// The service's [`McpConfig`] governs authentication and origin/host checks.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use armature_mcp::{
    ///     ApiTokenAuth, McpAuthConfig, McpAuthContext, McpConfig, McpController, McpService,
    ///     McpToolProvider, Result, ToolCallResult, ToolDefinition,
    /// };
    ///
    /// struct Hello;
    ///
    /// #[async_trait::async_trait]
    /// impl McpToolProvider for Hello {
    ///     fn tools(&self) -> Vec<ToolDefinition> {
    ///         vec![ToolDefinition::new(
    ///             "hello",
    ///             Some("Greet the caller"),
    ///             serde_json::json!({"type": "object"}),
    ///         )]
    ///     }
    ///
    ///     async fn call_tool(
    ///         &self,
    ///         auth: &McpAuthContext,
    ///         _name: &str,
    ///         _arguments: serde_json::Value,
    ///     ) -> Result<ToolCallResult> {
    ///         Ok(ToolCallResult::text(format!("hello {:?}", auth.subject)))
    ///     }
    /// }
    ///
    /// let config = McpConfig::new(McpAuthConfig::api_token(
    ///     ApiTokenAuth::new().add_token_with_scopes("secret-token", ["mcp:read"]),
    /// ));
    /// let service = McpService::with_config(config).with_tool_provider(Arc::new(Hello));
    /// let controller = McpController::from_service(service);
    /// # let _ = controller;
    /// ```
    pub fn from_service(service: McpService) -> Self {
        Self {
            service: Arc::new(service),
        }
    }

    /// Get a reference to the MCP service
    pub fn service(&self) -> &McpService {
        &self.service
    }

    /// Refuse requests whose `Origin` or `Host` is not allowed by the
    /// configuration (`403 Forbidden`). Browsers always send both on a
    /// cross-origin or DNS-rebound request, so this closes the
    /// browser-to-local-MCP-server path the MCP transport spec warns about.
    fn check_origin_and_host(&self, req: &HttpRequest) -> Result<(), Error> {
        let config = self.service.config();
        if !config.origin_allowed(req.headers.get("origin")) {
            return Err(Error::Forbidden("Origin not allowed".to_string()));
        }
        if !config.host_allowed(req.headers.get("host")) {
            return Err(Error::Forbidden("Host not allowed".to_string()));
        }
        Ok(())
    }

    /// Refuse only a bad `Host` (`403`). For public documents that
    /// browser-based clients fetch cross-origin, where an `Origin` check
    /// would defeat the purpose.
    fn check_host(&self, req: &HttpRequest) -> Result<(), Error> {
        if !self.service.config().host_allowed(req.headers.get("host")) {
            return Err(Error::Forbidden("Host not allowed".to_string()));
        }
        Ok(())
    }

    /// Handle POST /mcp - JSON-RPC endpoint
    ///
    /// Order: Origin/Host, then the `MCP-Protocol-Version` header (present
    /// but unsupported → `400`; absent is allowed; `initialize` is exempt
    /// because it negotiates the version), then authentication.
    pub async fn handle_request(&self, req: HttpRequest) -> Result<HttpResponse, Error> {
        self.check_origin_and_host(&req)?;
        // The MCP auth chain is HashMap-typed throughout; convert the request's
        // HeaderMap to a HashMap at this boundary.
        let headers: std::collections::HashMap<String, String> = req.headers.clone().into();

        // Read the body via `body_ref()`, not the public `body` field. When a
        // request comes off the wire, armature-core stores it zero-copy in
        // `HttpRequest`'s private `Bytes` slot and *clears* the legacy `body`
        // Vec (see `set_body_bytes`), so `&req.body` is empty for every real
        // request and only `body_ref()` returns the bytes. Reading `&req.body`
        // here made every JSON-RPC POST parse an empty string and fail with
        // `-32700 "EOF while parsing a value at line 1 column 0"`, even though
        // the body was on the wire. `body_ref()` returns the `Bytes` view when
        // set and falls back to the Vec otherwise, so it is correct for both
        // wire requests and hand-built `HttpRequest`s (the tests below).
        let parsed = crate::service::parse_body(req.body_ref());

        // `initialize` negotiates the version, so the header is not checked
        // for it; an unparseable body (no method) is checked like any other.
        let is_initialize = matches!(&parsed, Ok(r) if r.method == "initialize");
        if !is_initialize
            && let Some(version) = req.headers.get("mcp-protocol-version")
            && !crate::service::SUPPORTED_PROTOCOL_VERSIONS.contains(&version.trim())
        {
            let shown: String = version.chars().take(64).collect();
            let ellipsis = if version.chars().nth(64).is_some() {
                "..."
            } else {
                ""
            };
            let body = serde_json::json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": {
                    "code": -32600,
                    "message": format!(
                        "Unsupported MCP-Protocol-Version '{shown}{ellipsis}'; supported versions: {}",
                        crate::service::SUPPORTED_PROTOCOL_VERSIONS.join(", ")
                    ),
                },
            });
            return Ok(HttpResponse::new(400)
                .with_header("Content-Type".to_string(), "application/json".to_string())
                .with_body(body.to_string().into_bytes()));
        }

        match self.service.handle_parsed_checked(parsed, &headers).await {
            Ok(Some(response_json)) => Ok(HttpResponse::ok()
                .with_header("Content-Type".to_string(), "application/json".to_string())
                .with_body(response_json.into_bytes())),
            // JSON-RPC 2.0 §4.1 forbids replying to a notification, and MCP
            // Streamable HTTP says an accepted notification-only POST is
            // `202 Accepted` with no body.
            Ok(None) => Ok(HttpResponse::new(202)),
            // Only credential failures (401/403) reach here: the service turns
            // every other authentication error into a generic JSON-RPC error
            // (detail logged, never sent), so there is one flow.
            Err(e) => Ok(self.auth_failure_response(&e, &headers).unwrap_or_else(|| {
                tracing::error!(error = %e, "MCP request failed");
                let body = serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": null,
                    "error": {"code": -32603, "message": "Authentication service unavailable"},
                });
                // Reached by a notification whose authentication failed for a
                // non-credential reason: nothing was dispatched, so not 2xx.
                HttpResponse::new(503)
                    .with_header("Content-Type".to_string(), "application/json".to_string())
                    .with_body(body.to_string().into_bytes())
            })),
        }
    }

    /// Map an authentication-step failure to its HTTP response, or `None`
    /// when the error is not a credential problem.
    ///
    /// - [`McpError::Unauthorized`] → `401` with `WWW-Authenticate: Bearer`
    ///   (RFC 6750 / RFC 9728). With no credentials presented the challenge is
    ///   bare (plus `resource_metadata` when configured); with rejected
    ///   credentials it adds `error="invalid_token"`. "Presented" means the
    ///   `Authorization` header or any credential header the configured method
    ///   reads (e.g. an `ApiTokenAuth` custom header); a `Custom`
    ///   authenticator is opaque and only `Authorization` is considered.
    /// - [`McpError::InsufficientScope`] (or a `Custom` authenticator's
    ///   [`McpError::Forbidden`]) → `403` with `error="insufficient_scope"` and
    ///   the required `scope`, so OAuth clients step up instead of discarding
    ///   a valid token.
    ///
    /// The JSON-RPC error body (`id: null`) carries the error's message, which
    /// never contains the presented token.
    fn auth_failure_response(
        &self,
        error: &McpError,
        headers: &std::collections::HashMap<String, String>,
    ) -> Option<HttpResponse> {
        let config = self.service.config();
        let mut params = Vec::new();
        let status = match error {
            McpError::Unauthorized(_) => {
                let presented = config
                    .auth
                    .method
                    .credential_headers()
                    .iter()
                    .any(|name| headers.keys().any(|k| k.eq_ignore_ascii_case(name)));
                if presented {
                    params.push(r#"error="invalid_token""#.to_string());
                }
                401
            }
            McpError::Forbidden(_) | McpError::InsufficientScope(_) => {
                params.push(r#"error="insufficient_scope""#.to_string());
                // Name exactly what the method that rejected the token needs.
                // A `Custom` authenticator's `Forbidden` carries no scopes.
                match error {
                    McpError::InsufficientScope(required) if !required.is_empty() => {
                        params.push(format!(r#"scope="{}""#, quote_escape(&required.join(" "))));
                    }
                    _ => {}
                }
                403
            }
            _ => return None,
        };
        if let Some(url) = config.resource_metadata_url() {
            params.push(format!(r#"resource_metadata="{}""#, quote_escape(&url)));
        }
        let challenge = if params.is_empty() {
            "Bearer".to_string()
        } else {
            format!("Bearer {}", params.join(", "))
        };

        let body = serde_json::json!({
            "jsonrpc": "2.0",
            "id": null,
            "error": {"code": error.to_error_code(), "message": error.to_string()},
        });

        Some(
            HttpResponse::new(status)
                .with_header("WWW-Authenticate".to_string(), challenge)
                .with_header("Content-Type".to_string(), "application/json".to_string())
                .with_body(body.to_string().into_bytes()),
        )
    }

    /// Authenticate a GET request against the configured [`McpAuthConfig`],
    /// using `jsonrpc_method` to decide whether the `allow_list_unauthenticated`
    /// / `allow_init_unauthenticated` escape hatches apply (mirroring the
    /// semantics the JSON-RPC path applies to the equivalent call).
    ///
    /// [`GetAuth::Rejected`] is the `401` (with `WWW-Authenticate`) to return
    /// as-is; [`GetAuth::Authorized`] means the caller may proceed, with its
    /// context. Origin/Host failures and non-credential authenticator errors
    /// are `Err`.
    async fn authenticate_get(
        &self,
        req: &HttpRequest,
        jsonrpc_method: &str,
    ) -> Result<GetAuth, Error> {
        self.check_origin_and_host(req)?;
        self.authenticate_get_checked(req, jsonrpc_method).await
    }

    /// [`Self::authenticate_get`] for callers that have already run
    /// [`Self::check_origin_and_host`] on `req` (so it is not repeated).
    async fn authenticate_get_checked(
        &self,
        req: &HttpRequest,
        jsonrpc_method: &str,
    ) -> Result<GetAuth, Error> {
        let headers: std::collections::HashMap<String, String> = req.headers.clone().into();
        match self.service.authenticate(&headers, jsonrpc_method).await {
            Ok(ctx) => Ok(GetAuth::Authorized(ctx)),
            Err(e) => match self.auth_failure_response(&e, &headers) {
                Some(resp) => Ok(GetAuth::Rejected(resp)),
                None => {
                    // Detail goes to the log, not to the caller.
                    tracing::error!(error = %e, "MCP authentication failed internally");
                    Err(Error::Internal(
                        "Authentication service unavailable".to_string(),
                    ))
                }
            },
        }
    }

    /// Handle GET /.well-known/oauth-protected-resource[/mcp] — RFC 9728
    /// protected-resource metadata. Unauthenticated by design (clients read it
    /// to learn how to authenticate) but still subject to the Origin/Host
    /// check (the Origin check is skipped: it is a public document that
    /// browser-based clients fetch cross-origin, so the response carries
    /// `Access-Control-Allow-Origin: *`). `404` when no metadata is configured.
    pub async fn handle_protected_resource_metadata(
        &self,
        req: HttpRequest,
    ) -> Result<HttpResponse, Error> {
        self.check_host(&req)?;
        let Some(meta) = self.service.config().resource_metadata() else {
            return Ok(HttpResponse::not_found());
        };
        let body = serde_json::to_vec(meta).map_err(|e| Error::Internal(e.to_string()))?;
        Ok(HttpResponse::ok()
            .with_header("Content-Type".to_string(), "application/json".to_string())
            .with_header("Cache-Control".to_string(), "max-age=3600".to_string())
            .with_header("Access-Control-Allow-Origin".to_string(), "*".to_string())
            .with_body(body))
    }

    /// Handle GET /mcp - Returns server info and capabilities
    ///
    /// A `GET` that asks for `text/event-stream` is the Streamable HTTP
    /// transport's probe for a server-initiated stream. This server offers
    /// none, so it answers `405` with `Allow: POST` — after the Origin/Host
    /// check, but without requiring authentication.
    pub async fn handle_info(&self, req: HttpRequest) -> Result<HttpResponse, Error> {
        self.check_origin_and_host(&req)?;
        if accepts_event_stream(&req) {
            return Ok(HttpResponse::new(405).with_header("Allow".to_string(), "POST".to_string()));
        }
        let auth = match self.authenticate_get_checked(&req, "mcp/info").await? {
            GetAuth::Authorized(auth) => auth,
            GetAuth::Rejected(denied) => {
                return Ok(denied);
            }
        };

        let config = self.service.config();
        let tools = self.service.list_tools_for(&auth);
        let resources = self.service.list_resources_for(&auth);
        let prompts = self.service.list_prompts_for(&auth);

        let info = serde_json::json!({
            "name": config.server_name,
            "version": config.server_version,
            "protocol": crate::service::MCP_PROTOCOL_VERSION,
            "capabilities": {
                "tools": config.enable_tools,
                "resources": config.enable_resources,
                "prompts": config.enable_prompts
            },
            "tools_count": tools.len(),
            "resources_count": resources.len(),
            "prompts_count": prompts.len(),
            "endpoints": {
                "jsonrpc": "POST /mcp",
                "info": "GET /mcp",
                "tools": "GET /mcp/tools",
                "resources": "GET /mcp/resources"
            }
        });

        Ok(HttpResponse::ok()
            .with_header("Content-Type".to_string(), "application/json".to_string())
            .with_body(serde_json::to_string_pretty(&info).unwrap().into_bytes()))
    }

    /// Handle GET /mcp/tools - List all available tools
    pub async fn handle_list_tools(&self, req: HttpRequest) -> Result<HttpResponse, Error> {
        let auth = match self.authenticate_get(&req, "tools/list").await? {
            GetAuth::Authorized(auth) => auth,
            GetAuth::Rejected(denied) => {
                return Ok(denied);
            }
        };

        let tools = self.service.list_tools_for(&auth);

        let response = serde_json::json!({
            "tools": tools
        });

        Ok(HttpResponse::ok()
            .with_header("Content-Type".to_string(), "application/json".to_string())
            .with_body(
                serde_json::to_string_pretty(&response)
                    .unwrap()
                    .into_bytes(),
            ))
    }

    /// Handle GET /mcp/resources - List all available resources
    pub async fn handle_list_resources(&self, req: HttpRequest) -> Result<HttpResponse, Error> {
        let auth = match self.authenticate_get(&req, "resources/list").await? {
            GetAuth::Authorized(auth) => auth,
            GetAuth::Rejected(denied) => {
                return Ok(denied);
            }
        };

        let resources = self.service.list_resources_for(&auth);

        let response = serde_json::json!({
            "resources": resources
        });

        Ok(HttpResponse::ok()
            .with_header("Content-Type".to_string(), "application/json".to_string())
            .with_body(
                serde_json::to_string_pretty(&response)
                    .unwrap()
                    .into_bytes(),
            ))
    }
}

/// Outcome of authenticating a GET request.
enum GetAuth {
    /// The caller may proceed, with its authenticated context.
    Authorized(McpAuthContext),
    /// The response (`401` + challenge) to return as-is.
    Rejected(HttpResponse),
}

/// Escape a value for use inside a quoted-string header parameter.
fn quote_escape(value: &str) -> String {
    value.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Extension trait to add MCP routes to a Router
pub trait McpRouterExt {
    /// Add MCP endpoint routes with authentication
    ///
    /// # Example
    ///
    /// ```ignore
    /// use armature_mcp::{McpRouterExt, McpAuthConfig, ApiTokenAuth};
    ///
    /// // API token authentication
    /// let router = Router::new()
    ///     .with_mcp_auth(McpAuthConfig::api_token(
    ///         ApiTokenAuth::new().with_tokens(vec!["secret-token-123"])
    ///     ));
    ///
    /// // JWT authentication
    /// let router = Router::new()
    ///     .with_mcp_auth(McpAuthConfig::jwt(
    ///         JwtAuth::new()
    ///             .with_secret("my-jwt-secret")
    ///             .with_issuer("my-app")
    ///     ));
    /// ```
    fn with_mcp_auth(self, auth: McpAuthConfig) -> Self;

    /// Add MCP endpoint routes with custom configuration
    fn with_mcp_config(self, config: McpConfig) -> Self;
}

impl McpRouterExt for armature_core::routing::Router {
    fn with_mcp_auth(self, auth: McpAuthConfig) -> Self {
        self.with_mcp_config(McpConfig::new(auth))
    }

    fn with_mcp_config(mut self, config: McpConfig) -> Self {
        let controller = Arc::new(McpController::with_config(config));

        // POST /mcp - JSON-RPC endpoint
        let ctrl = controller.clone();
        self.post("/mcp", move |req: HttpRequest| {
            let ctrl = ctrl.clone();
            async move { ctrl.handle_request(req).await }
        });

        // GET /.well-known/oauth-protected-resource[/mcp] - RFC 9728 metadata
        // Mounted at the bare root, `/mcp`, and the path derived from the
        // configured resource (what `WWW-Authenticate` advertises), e.g.
        // `/.well-known/oauth-protected-resource/v1/mcp`.
        let mut metadata_paths = vec![
            "/.well-known/oauth-protected-resource".to_string(),
            "/.well-known/oauth-protected-resource/mcp".to_string(),
        ];
        if let Some(meta) = controller.service().config().resource_metadata() {
            let derived = meta.well_known_path();
            if !metadata_paths.contains(&derived) {
                metadata_paths.push(derived);
            }
        }
        for path in metadata_paths {
            let ctrl = controller.clone();
            self.get(&path, move |req: HttpRequest| {
                let ctrl = ctrl.clone();
                async move { ctrl.handle_protected_resource_metadata(req).await }
            });
        }

        // GET /mcp - Server info
        let ctrl = controller.clone();
        self.get("/mcp", move |req: HttpRequest| {
            let ctrl = ctrl.clone();
            async move { ctrl.handle_info(req).await }
        });

        // GET /mcp/tools - List tools
        let ctrl = controller.clone();
        self.get("/mcp/tools", move |req: HttpRequest| {
            let ctrl = ctrl.clone();
            async move { ctrl.handle_list_tools(req).await }
        });

        // GET /mcp/resources - List resources
        let ctrl = controller;
        self.get("/mcp/resources", move |req: HttpRequest| {
            let ctrl = ctrl.clone();
            async move { ctrl.handle_list_resources(req).await }
        });

        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::McpAuthContext;
    use crate::error::{McpError, Result as McpResult};
    use crate::tool::McpToolProvider;
    use crate::types::{ToolCallResult, ToolDefinition};
    use async_trait::async_trait;
    use serde_json::Value;

    /// A dynamically-registered tool provider (the code path the compile-time
    /// inventory registry does NOT cover).
    struct DynToolProvider;

    #[async_trait]
    impl McpToolProvider for DynToolProvider {
        fn tools(&self) -> Vec<ToolDefinition> {
            vec![ToolDefinition {
                name: "dyn_tool".to_string(),
                description: Some("registered dynamically".to_string()),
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
        ) -> McpResult<ToolCallResult> {
            if name == "dyn_tool" {
                Ok(ToolCallResult::text(arguments.to_string()))
            } else {
                Err(McpError::ToolNotFound(name.to_string()))
            }
        }
    }

    fn body_json(resp: &HttpResponse) -> Value {
        serde_json::from_slice(&resp.body).expect("response body should be valid JSON")
    }

    fn get_request(path: &str) -> HttpRequest {
        HttpRequest::new("GET", path.to_string())
    }

    fn get_request_with_auth(path: &str, header_value: &str) -> HttpRequest {
        let mut req = get_request(path);
        req.headers
            .insert("Authorization", header_value.to_string());
        req
    }

    fn post_request(body: &str) -> HttpRequest {
        let mut req = HttpRequest::new("POST", "/mcp".to_string());
        req.set_body(body.as_bytes().to_vec());
        req
    }

    /// Build a POST the way a request coming off the wire is built: the body
    /// is stored via `set_body_bytes` (zero-copy `Bytes`). On armature-core
    /// 0.7 this *cleared* the legacy `body` Vec, so a handler reading `&req.body`
    /// saw an empty slice while `body_ref()` still returned the bytes — the
    /// production regression. The original `post_request` used `set_body`,
    /// which populates whatever the legacy path reads, so it never exercised
    /// the wire shape. Reading through `body_ref()` is correct on every core
    /// version; this helper pins the wire path regardless of how the current
    /// core stores the body internally.
    fn post_request_from_wire(body: &str) -> HttpRequest {
        let mut req = HttpRequest::new("POST", "/mcp".to_string());
        req.set_body_bytes(armature_core::Bytes::copy_from_slice(body.as_bytes()));
        req
    }

    /// Regression: a JSON-RPC POST whose body is stored the wire way (zero-copy
    /// `Bytes`, legacy Vec cleared) is parsed, not rejected as empty.
    ///
    /// Reading `&req.body` instead of `req.body_ref()` made every real POST
    /// fail with `-32700 "EOF while parsing a value at line 1 column 0"` — the
    /// parser was handed the emptied legacy Vec. This pins the fix.
    #[tokio::test]
    async fn wire_body_is_read_not_the_empty_legacy_vec() {
        let controller = McpController::with_config(McpConfig::new(McpAuthConfig::insecure_none()));
        let resp = controller
            .handle_request(post_request_from_wire(
                r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"t","version":"1"}}}"#,
            ))
            .await
            .expect("handle_request");
        let json = body_json(&resp);
        assert!(
            json.get("error").is_none(),
            "wire-shaped body must parse, got error: {json}"
        );
        assert_eq!(
            json.get("id").and_then(|v| v.as_i64()),
            Some(1),
            "the initialize result echoes the request id: {json}"
        );
        assert!(
            json.get("result").is_some(),
            "initialize returns a result: {json}"
        );
    }

    /// JSON-RPC 2.0 §4.1: a notification (no `id`) gets no reply. Over HTTP
    /// that means an empty `202 Accepted` (MCP Streamable HTTP), not a
    /// `-32601` JSON body.
    #[tokio::test]
    async fn post_notification_returns_202_with_no_body() {
        let controller = McpController::with_config(McpConfig::new(McpAuthConfig::insecure_none()));

        let resp = controller
            .handle_request(post_request(
                r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            ))
            .await
            .unwrap();

        assert_eq!(resp.status, 202);
        assert!(resp.body.is_empty(), "a notification must get no body");
    }

    #[tokio::test]
    async fn post_request_with_id_still_returns_a_json_body() {
        let controller = McpController::with_config(McpConfig::new(McpAuthConfig::insecure_none()));

        let resp = controller
            .handle_request(post_request(r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#))
            .await
            .unwrap();

        assert_eq!(resp.status, 200);
        assert!(body_json(&resp).get("result").is_some());
    }

    #[tokio::test]
    async fn handle_list_tools_includes_dynamically_registered_provider() {
        let service = McpService::with_config(McpConfig::new(McpAuthConfig::insecure_none()))
            .with_tool_provider(Arc::new(DynToolProvider));
        let controller = McpController::from_service(service);

        let resp = controller
            .handle_list_tools(get_request("/mcp/tools"))
            .await
            .unwrap();
        let json = body_json(&resp);
        let tools = json
            .get("tools")
            .and_then(|t| t.as_array())
            .expect("`tools` array");

        // The GET handler must report the SAME merged view as `tools/list`,
        // so the dynamically-registered provider's tool must appear here.
        assert!(
            tools
                .iter()
                .any(|t| t.get("name").and_then(|n| n.as_str()) == Some("dyn_tool")),
            "GET /mcp/tools omitted the dynamically-registered provider's tool"
        );
    }

    /// `GET /mcp/tools` and `GET /mcp` must filter by the caller's scopes,
    /// like `tools/list` does.
    #[tokio::test]
    async fn get_endpoints_list_only_tools_the_caller_may_use() {
        use crate::auth::ApiTokenAuth;

        let auth = McpAuthConfig::api_token(
            ApiTokenAuth::new().add_token_with_scopes("reader", ["crm:read"]),
        )
        .require_tool_scopes("dyn_tool", ["crm:send"]);
        let service = McpService::with_config(McpConfig::new(auth))
            .with_tool_provider(Arc::new(DynToolProvider));
        let controller = McpController::from_service(service);

        let resp = controller
            .handle_list_tools(get_request_with_auth("/mcp/tools", "Bearer reader"))
            .await
            .unwrap();
        let json = body_json(&resp);
        assert_eq!(json["tools"].as_array().map(Vec::len), Some(0));

        let resp = controller
            .handle_info(get_request_with_auth("/mcp", "Bearer reader"))
            .await
            .unwrap();
        assert_eq!(body_json(&resp)["tools_count"].as_u64(), Some(0));
    }

    #[tokio::test]
    async fn get_mcp_with_event_stream_accept_is_405() {
        use crate::auth::ApiTokenAuth;
        // Auth is required, yet the probe is answered 405 without credentials.
        let controller = McpController::with_config(McpConfig::new(McpAuthConfig::api_token(
            ApiTokenAuth::new().add_token("t"),
        )));
        for accept in [
            "text/event-stream",
            "application/json, TEXT/Event-Stream;q=0.9",
        ] {
            let mut req = get_request("/mcp");
            req.headers.insert("Accept", accept.to_string());
            let resp = controller.handle_info(req).await.unwrap();
            assert_eq!(resp.status, 405, "accept: {accept}");
            assert_eq!(resp.headers.get("Allow").map(String::as_str), Some("POST"));
            assert!(resp.body.is_empty());
        }

        // Origin check still runs first.
        let mut req = get_request("/mcp");
        req.headers
            .insert("Accept", "text/event-stream".to_string());
        req.headers
            .insert("Origin", "https://evil.example".to_string());
        assert_eq!(
            controller.handle_info(req).await.unwrap_err().status_code(),
            403
        );

        // Other Accept values keep the JSON info response.
        let open = McpController::with_config(McpConfig::new(McpAuthConfig::insecure_none()));
        let mut req = get_request("/mcp");
        req.headers.insert("Accept", "application/json".to_string());
        assert_eq!(open.handle_info(req).await.unwrap().status, 200);
    }

    #[tokio::test]
    async fn handle_info_reports_the_current_protocol_version() {
        let open = McpController::with_config(McpConfig::new(McpAuthConfig::insecure_none()));
        let resp = open.handle_info(get_request("/mcp")).await.unwrap();
        assert_eq!(
            body_json(&resp).get("protocol").and_then(|p| p.as_str()),
            Some(crate::service::MCP_PROTOCOL_VERSION)
        );
    }

    #[tokio::test]
    async fn handle_info_tools_count_includes_dynamically_registered_provider() {
        let service = McpService::with_config(McpConfig::new(McpAuthConfig::insecure_none()))
            .with_tool_provider(Arc::new(DynToolProvider));
        let controller = McpController::from_service(service);

        let resp = controller.handle_info(get_request("/mcp")).await.unwrap();
        let json = body_json(&resp);

        assert_eq!(
            json.get("tools_count").and_then(|c| c.as_u64()),
            Some(1),
            "GET /mcp info under-counted the merged tools"
        );
    }

    /// Regression test for a CRITICAL auth-bypass finding: `GET /mcp/tools`
    /// and `GET /mcp/resources` previously never called `authenticate()` at
    /// all, so they served tool/resource data to unauthenticated clients no
    /// matter what `McpAuthConfig` was configured. Against the pre-fix code
    /// (handlers took no `HttpRequest` and never consulted auth), this test
    /// would have failed because `handle_list_tools`/`handle_list_resources`
    /// unconditionally returned `Ok(HttpResponse::ok())` with tool/resource
    /// data — never `Err(Error::Unauthorized(_))` — regardless of headers.
    #[tokio::test]
    async fn get_endpoints_reject_requests_without_valid_auth() {
        use crate::auth::{ApiTokenAuth, McpAuthConfig};

        let config = McpConfig::new(McpAuthConfig::api_token(
            ApiTokenAuth::new().with_tokens(vec!["secret-token"]),
        ));
        let service = McpService::with_config(config).with_tool_provider(Arc::new(DynToolProvider));
        let controller = McpController::from_service(service);

        // No Authorization header at all.
        let resp = controller
            .handle_list_tools(get_request("/mcp/tools"))
            .await
            .expect("a 401 is a response, not a framework error");
        assert_eq!(
            resp.status, 401,
            "GET /mcp/tools must reject unauthenticated requests"
        );

        // Invalid token.
        let bad_req = get_request_with_auth("/mcp/tools", "Bearer wrong-token");
        let resp = controller.handle_list_tools(bad_req).await.unwrap();
        assert_eq!(
            resp.status, 401,
            "GET /mcp/tools must reject invalid tokens"
        );

        // Same for GET /mcp/resources.
        let resp = controller
            .handle_list_resources(get_request("/mcp/resources"))
            .await
            .unwrap();
        assert_eq!(
            resp.status, 401,
            "GET /mcp/resources must reject unauthenticated requests"
        );

        // Same for GET /mcp (info).
        let resp = controller.handle_info(get_request("/mcp")).await.unwrap();
        assert_eq!(
            resp.status, 401,
            "GET /mcp must reject unauthenticated requests"
        );
    }

    #[tokio::test]
    async fn get_endpoints_accept_requests_with_valid_auth() {
        use crate::auth::{ApiTokenAuth, McpAuthConfig};

        let config = McpConfig::new(McpAuthConfig::api_token(
            ApiTokenAuth::new().with_tokens(vec!["secret-token"]),
        ));
        let service = McpService::with_config(config).with_tool_provider(Arc::new(DynToolProvider));
        let controller = McpController::from_service(service);

        let good_req = |path: &str| get_request_with_auth(path, "Bearer secret-token");

        let resp = controller
            .handle_list_tools(good_req("/mcp/tools"))
            .await
            .expect("valid token should be accepted for GET /mcp/tools");
        let json = body_json(&resp);
        let tools = json
            .get("tools")
            .and_then(|t| t.as_array())
            .expect("`tools` array");
        assert!(
            tools
                .iter()
                .any(|t| t.get("name").and_then(|n| n.as_str()) == Some("dyn_tool")),
            "authenticated GET /mcp/tools should still return the expected tool list"
        );

        controller
            .handle_list_resources(good_req("/mcp/resources"))
            .await
            .expect("valid token should be accepted for GET /mcp/resources");

        controller
            .handle_info(good_req("/mcp"))
            .await
            .expect("valid token should be accepted for GET /mcp");
    }

    /// H13: DNS-rebinding / cross-origin protection. A browser on an
    /// attacker origin (or a rebound host name) must be refused before
    /// authentication even runs; non-browser requests without `Origin` pass.
    #[tokio::test]
    async fn origin_and_host_are_validated_on_every_endpoint() {
        let controller = McpController::with_config(McpConfig::new(McpAuthConfig::insecure_none()));
        let ping = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;

        let mut cross_origin = post_request(ping);
        cross_origin
            .headers
            .insert("Origin", "https://evil.example".to_string());
        let err = controller.handle_request(cross_origin).await.unwrap_err();
        assert_eq!(err.status_code(), 403);

        let mut rebound = post_request(ping);
        rebound
            .headers
            .insert("Host", "attacker.example:3000".to_string());
        let err = controller.handle_request(rebound).await.unwrap_err();
        assert_eq!(err.status_code(), 403);

        let mut rebound_get = get_request("/mcp/tools");
        rebound_get
            .headers
            .insert("Host", "attacker.example".to_string());
        let err = controller.handle_list_tools(rebound_get).await.unwrap_err();
        assert_eq!(err.status_code(), 403);

        let mut local = post_request(ping);
        local.headers.insert("Host", "localhost:3000".to_string());
        assert_eq!(controller.handle_request(local).await.unwrap().status, 200);

        let controller = McpController::with_config(
            McpConfig::new(McpAuthConfig::insecure_none())
                .with_allowed_origins(["https://app.example"]),
        );
        let mut allowed = post_request(ping);
        allowed
            .headers
            .insert("Origin", "https://app.example".to_string());
        assert_eq!(
            controller.handle_request(allowed).await.unwrap().status,
            200
        );
    }

    // ---- 401 / WWW-Authenticate / RFC 9728 metadata ----

    use crate::auth::ApiTokenAuth;
    use crate::metadata::ProtectedResourceMetadata;

    const INIT: &str = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#;
    const LIST: &str = r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#;
    const META_URL: &str = "http://localhost/.well-known/oauth-protected-resource/mcp";

    fn token_config() -> McpConfig {
        // `initialize` is unauthenticated by default; require credentials so
        // every request here exercises the 401 path.
        McpConfig::new(
            McpAuthConfig::api_token(ApiTokenAuth::new().with_tokens(vec!["secret-token"]))
                .allow_init_unauthenticated(false),
        )
    }

    fn meta_config() -> McpConfig {
        token_config().with_resource_metadata(
            ProtectedResourceMetadata::new("http://localhost/mcp", "http://localhost")
                .with_scopes(["mcp:read", "mcp:write"]),
        )
    }

    fn www_authenticate(resp: &HttpResponse) -> String {
        resp.headers
            .get("WWW-Authenticate")
            .cloned()
            .expect("WWW-Authenticate header")
    }

    #[tokio::test]
    async fn post_without_token_is_401_with_www_authenticate() {
        let controller = McpController::with_config(meta_config());
        let resp = controller.handle_request(post_request(INIT)).await.unwrap();
        assert_eq!(resp.status, 401);
        assert_eq!(
            www_authenticate(&resp),
            format!(r#"Bearer resource_metadata="{META_URL}""#)
        );
        let json = body_json(&resp);
        assert_eq!(json["error"]["code"], -32001);
        assert!(json["id"].is_null());
    }

    #[tokio::test]
    async fn post_without_token_and_no_metadata_is_401_plain_bearer() {
        let controller = McpController::with_config(token_config());
        let resp = controller.handle_request(post_request(INIT)).await.unwrap();
        assert_eq!(resp.status, 401);
        assert_eq!(www_authenticate(&resp), "Bearer");
    }

    #[tokio::test]
    async fn post_with_bad_token_is_401_invalid_token() {
        let controller = McpController::with_config(meta_config());
        let mut req = post_request(INIT);
        req.headers
            .insert("Authorization", "Bearer wrong-token".to_string());
        let resp = controller.handle_request(req).await.unwrap();
        assert_eq!(resp.status, 401);
        assert_eq!(
            www_authenticate(&resp),
            format!(r#"Bearer error="invalid_token", resource_metadata="{META_URL}""#)
        );
        let body = String::from_utf8_lossy(&resp.body).to_string();
        assert!(!body.contains("wrong-token"), "token must not be echoed");
    }

    #[tokio::test]
    async fn notification_without_token_is_401_not_202() {
        let controller = McpController::with_config(token_config());
        let resp = controller
            .handle_request(post_request(
                r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status, 401);
    }

    #[tokio::test]
    async fn get_without_token_is_401_with_www_authenticate() {
        let controller = McpController::with_config(meta_config());
        let resp = controller
            .handle_list_tools(get_request("/mcp/tools"))
            .await
            .unwrap();
        assert_eq!(resp.status, 401);
        assert_eq!(
            www_authenticate(&resp),
            format!(r#"Bearer resource_metadata="{META_URL}""#)
        );
    }

    struct BrokenAuth;

    #[async_trait]
    impl crate::auth::McpAuthenticator for BrokenAuth {
        async fn authenticate(
            &self,
            _headers: &std::collections::HashMap<String, String>,
        ) -> McpResult<crate::auth::McpAuthContext> {
            Err(McpError::Internal("db down".into()))
        }
    }

    #[tokio::test]
    async fn authenticator_internal_error_is_jsonrpc_not_401() {
        let controller = McpController::with_config(McpConfig::new(
            McpAuthConfig::custom(Arc::new(BrokenAuth)).allow_init_unauthenticated(false),
        ));
        let resp = controller.handle_request(post_request(INIT)).await.unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(body_json(&resp)["error"]["code"], -32603);
    }

    #[tokio::test]
    async fn authenticator_internal_error_detail_is_not_leaked_on_post() {
        let controller = McpController::with_config(McpConfig::new(
            McpAuthConfig::custom(Arc::new(BrokenAuth)).allow_init_unauthenticated(false),
        ));
        let resp = controller.handle_request(post_request(INIT)).await.unwrap();
        assert_eq!(resp.status, 200);
        let body = body_json(&resp);
        assert_eq!(body["error"]["code"], -32603);
        assert_eq!(
            body["error"]["message"],
            "Authentication service unavailable"
        );
        assert_eq!(body["id"], 1);
        assert!(!String::from_utf8_lossy(&resp.body).contains("db down"));
    }

    /// One-shot-per-connection stub answering every request with `status`.
    async fn stub_endpoint(status: u16) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = [0u8; 4096];
                    let _ = socket.read(&mut buf).await;
                    let response = format!(
                        "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        format!("http://{addr}")
    }

    fn oauth_post(auth: crate::auth::OAuth2Auth) -> (McpController, HttpRequest) {
        let controller = McpController::with_config(McpConfig::new(
            McpAuthConfig::oauth2(auth).allow_init_unauthenticated(false),
        ));
        let mut req = post_request(INIT);
        req.headers
            .insert("Authorization", "Bearer some-token".to_string());
        (controller, req)
    }

    #[tokio::test]
    async fn oauth2_endpoint_outages_answer_200_jsonrpc_not_401() {
        let userinfo = stub_endpoint(503).await;
        let introspection = stub_endpoint(503).await;
        let auths = [
            crate::auth::OAuth2Auth::new().with_user_info(userinfo.clone()),
            crate::auth::OAuth2Auth::new().with_introspection(
                introspection.clone(),
                "id",
                "secret",
            ),
        ];
        for (auth, url) in auths.into_iter().zip([userinfo, introspection]) {
            let (controller, req) = oauth_post(auth);
            let resp = controller.handle_request(req).await.unwrap();
            assert_eq!(resp.status, 200);
            assert!(!resp.headers.contains_key("WWW-Authenticate"));
            let text = String::from_utf8_lossy(&resp.body).to_string();
            assert!(body_json(&resp)["error"].is_object());
            assert!(!text.contains(&url), "endpoint URL leaked: {text}");
        }
    }

    #[tokio::test]
    async fn oauth2_userinfo_401_answers_http_401() {
        let (controller, req) =
            oauth_post(crate::auth::OAuth2Auth::new().with_user_info(stub_endpoint(401).await));
        let resp = controller.handle_request(req).await.unwrap();
        assert_eq!(resp.status, 401);
    }

    #[tokio::test]
    async fn unsupported_protocol_version_header_is_400() {
        let controller = McpController::with_config(McpConfig::new(McpAuthConfig::insecure_none()));
        let mut bad = post_request(LIST);
        bad.headers
            .insert("MCP-Protocol-Version", "1999-01-01".to_string());
        let resp = controller.handle_request(bad).await.unwrap();
        assert_eq!(resp.status, 400);
        let body = body_json(&resp);
        assert_eq!(body["error"]["code"], -32600);
        let message = body["error"]["message"].as_str().unwrap();
        for v in crate::service::SUPPORTED_PROTOCOL_VERSIONS {
            assert!(message.contains(v), "{message}");
        }

        for version in crate::service::SUPPORTED_PROTOCOL_VERSIONS {
            let mut ok = post_request(INIT);
            ok.headers
                .insert("MCP-Protocol-Version", version.to_string());
            assert_eq!(controller.handle_request(ok).await.unwrap().status, 200);
        }
        let absent = controller.handle_request(post_request(INIT)).await.unwrap();
        assert_eq!(absent.status, 200);
    }

    #[tokio::test]
    async fn initialize_is_exempt_from_the_version_header_check() {
        let controller = McpController::with_config(McpConfig::new(McpAuthConfig::insecure_none()));
        let mut init = post_request(INIT);
        init.headers
            .insert("MCP-Protocol-Version", "2099-01-01".to_string());
        let resp = controller.handle_request(init).await.unwrap();
        assert_eq!(resp.status, 200);
        assert!(body_json(&resp)["result"].is_object());

        let mut list = post_request(LIST);
        list.headers
            .insert("MCP-Protocol-Version", "2099-01-01".to_string());
        assert_eq!(controller.handle_request(list).await.unwrap().status, 400);
    }

    #[tokio::test]
    async fn echoed_protocol_version_is_truncated_on_a_char_boundary() {
        let controller = McpController::with_config(McpConfig::new(McpAuthConfig::insecure_none()));
        let mut req = post_request(LIST);
        req.headers.insert("MCP-Protocol-Version", "é".repeat(500));
        let resp = controller.handle_request(req).await.unwrap();
        assert_eq!(resp.status, 400);
        let body = body_json(&resp);
        let message = body["error"]["message"].as_str().unwrap();
        assert!(message.len() < 300, "{}", message.len());
        assert!(message.contains(&"é".repeat(64)));
        assert!(!message.contains(&"é".repeat(65)));
    }

    #[tokio::test]
    async fn notification_during_auth_outage_is_503_and_request_is_200() {
        let controller = McpController::with_config(McpConfig::new(
            McpAuthConfig::custom(Arc::new(BrokenAuth)).allow_init_unauthenticated(false),
        ));
        let resp = controller
            .handle_request(post_request(
                r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status, 503);
        let body = body_json(&resp);
        assert_eq!(body["error"]["code"], -32603);
        assert_eq!(
            body["error"]["message"],
            "Authentication service unavailable"
        );
        assert!(body["id"].is_null());
        assert!(!String::from_utf8_lossy(&resp.body).contains("db down"));

        let resp = controller.handle_request(post_request(INIT)).await.unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(body_json(&resp)["error"]["code"], -32603);
    }

    #[tokio::test]
    async fn protocol_version_is_checked_after_origin_and_before_auth() {
        let controller = McpController::with_config(token_config());
        let mut req = post_request(LIST);
        req.headers
            .insert("MCP-Protocol-Version", "1999-01-01".to_string());
        // No token, yet 400 (not 401): the version check precedes auth.
        assert_eq!(controller.handle_request(req).await.unwrap().status, 400);

        let mut req = post_request(LIST);
        req.headers
            .insert("MCP-Protocol-Version", "1999-01-01".to_string());
        req.headers
            .insert("Origin", "https://evil.example".to_string());
        assert_eq!(
            controller
                .handle_request(req)
                .await
                .unwrap_err()
                .status_code(),
            403
        );
    }

    #[tokio::test]
    async fn metadata_is_readable_cross_origin_but_host_checked() {
        let controller = McpController::with_config(meta_config());
        let mut cross = get_request("/.well-known/oauth-protected-resource/mcp");
        cross
            .headers
            .insert("Origin", "https://inspector.example".to_string());
        let resp = controller
            .handle_protected_resource_metadata(cross)
            .await
            .unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(
            resp.headers
                .get("Access-Control-Allow-Origin")
                .map(String::as_str),
            Some("*")
        );

        let mut rebound = get_request("/.well-known/oauth-protected-resource/mcp");
        rebound
            .headers
            .insert("Host", "attacker.example".to_string());
        let err = controller
            .handle_protected_resource_metadata(rebound)
            .await
            .unwrap_err();
        assert_eq!(err.status_code(), 403);
    }

    #[tokio::test]
    async fn metadata_endpoint_serves_rfc9728_json() {
        let controller = McpController::with_config(meta_config());
        let resp = controller
            .handle_protected_resource_metadata(get_request(
                "/.well-known/oauth-protected-resource/mcp",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(
            resp.headers.get("Cache-Control").map(String::as_str),
            Some("max-age=3600")
        );
        assert_eq!(
            body_json(&resp),
            serde_json::json!({
                "resource": "http://localhost/mcp",
                "authorization_servers": ["http://localhost"],
                "bearer_methods_supported": ["header"],
                "scopes_supported": ["mcp:read", "mcp:write"],
            })
        );
    }

    #[tokio::test]
    async fn metadata_endpoint_404_when_unconfigured() {
        let controller = McpController::with_config(token_config());
        let resp = controller
            .handle_protected_resource_metadata(get_request(
                "/.well-known/oauth-protected-resource",
            ))
            .await
            .unwrap();
        assert_eq!(resp.status, 404);
    }

    #[tokio::test]
    async fn metadata_endpoint_still_checks_host() {
        let controller = McpController::with_config(meta_config());
        let mut req = get_request("/.well-known/oauth-protected-resource");
        req.headers.insert("Host", "attacker.example".to_string());
        let err = controller
            .handle_protected_resource_metadata(req)
            .await
            .unwrap_err();
        assert_eq!(err.status_code(), 403);
    }

    fn scoped_config() -> McpConfig {
        McpConfig::new(
            McpAuthConfig::api_token(
                ApiTokenAuth::new()
                    .with_tokens(vec!["secret-token"])
                    .with_granted_scopes(["mcp:read"])
                    .with_scopes(["mcp:read", "mcp:write"]),
            )
            .allow_init_unauthenticated(false),
        )
        .with_resource_metadata(ProtectedResourceMetadata::new(
            "http://localhost/mcp",
            "http://localhost",
        ))
    }

    #[tokio::test]
    async fn valid_token_missing_required_scope_is_403_insufficient_scope() {
        let controller = McpController::with_config(scoped_config());
        let mut req = post_request(INIT);
        req.headers
            .insert("Authorization", "Bearer secret-token".to_string());
        let resp = controller.handle_request(req).await.unwrap();
        assert_eq!(resp.status, 403);
        assert_eq!(
            www_authenticate(&resp),
            format!(
                r#"Bearer error="insufficient_scope", scope="mcp:read mcp:write", resource_metadata="{META_URL}""#
            )
        );
        assert_eq!(body_json(&resp)["error"]["code"], -32003);

        // Same on GET.
        let resp = controller
            .handle_list_tools(get_request_with_auth("/mcp/tools", "Bearer secret-token"))
            .await
            .unwrap();
        assert_eq!(resp.status, 403);
        assert!(www_authenticate(&resp).contains(r#"error="insufficient_scope""#));
    }

    /// With `AnyOf`, the 403 challenge lists only the scopes of the
    /// alternatives that actually rejected the token.
    #[tokio::test]
    async fn any_of_403_names_only_the_failing_alternatives_scopes() {
        use crate::auth::{JwtAuth, McpAuthMethod};
        let config = McpConfig::new(
            McpAuthConfig::any_of(vec![
                McpAuthMethod::ApiToken(
                    ApiTokenAuth::new()
                        .with_tokens(vec!["secret-token"])
                        .with_granted_scopes(["other"])
                        .with_scopes(["crm:read"]),
                ),
                McpAuthMethod::Jwt(
                    JwtAuth::new()
                        .with_secret("Zq3v9Lw2Rk8Xp1Tn6Yb4Hc7Md0Fs5Gj2Ab")
                        .with_scopes(["crm:admin"]),
                ),
            ])
            .allow_init_unauthenticated(false),
        );
        let controller = McpController::with_config(config);
        let mut req = post_request(INIT);
        req.headers
            .insert("Authorization", "Bearer secret-token".to_string());
        let resp = controller.handle_request(req).await.unwrap();
        assert_eq!(resp.status, 403);
        assert_eq!(
            www_authenticate(&resp),
            r#"Bearer error="insufficient_scope", scope="crm:read""#
        );
    }

    /// Per-tool authorization stays a JSON-RPC -32003 with HTTP 200.
    #[tokio::test]
    async fn per_tool_scope_denial_stays_jsonrpc_200() {
        let controller = McpController::with_config(McpConfig::new(
            McpAuthConfig::insecure_none().require_tool_scopes("dyn_tool", ["admin"]),
        ));
        let resp = controller
            .handle_request(post_request(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"dyn_tool","arguments":{}}}"#,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status, 200);
        assert_eq!(body_json(&resp)["error"]["code"], -32003);
    }

    /// Provider tool that echoes the caller context it receives.
    struct WhoAmIProvider;

    #[async_trait]
    impl McpToolProvider for WhoAmIProvider {
        fn tools(&self) -> Vec<ToolDefinition> {
            vec![ToolDefinition::new(
                "whoami",
                Some("Report the caller"),
                serde_json::json!({"type": "object"}),
            )]
        }

        async fn call_tool(
            &self,
            auth: &McpAuthContext,
            name: &str,
            _arguments: Value,
        ) -> McpResult<ToolCallResult> {
            if name == "whoami" {
                Ok(ToolCallResult::text(format!(
                    "{}|{}",
                    auth.auth_method,
                    auth.scopes.join(",")
                )))
            } else {
                Err(McpError::ToolNotFound(name.to_string()))
            }
        }
    }

    fn authed_post(controller_body: &str) -> HttpRequest {
        let mut req = post_request(controller_body);
        req.headers
            .insert("Authorization", "Bearer secret-token".to_string());
        req
    }

    #[tokio::test]
    async fn from_service_serves_provider_tools_with_caller_context() {
        let config = McpConfig::new(McpAuthConfig::api_token(
            ApiTokenAuth::new().add_token_with_scopes("secret-token", ["mcp:read"]),
        ));
        let service = McpService::with_config(config).with_tool_provider(Arc::new(WhoAmIProvider));
        let controller = McpController::from_service(service);

        let resp = controller
            .handle_request(authed_post(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status, 200);
        let names: Vec<String> = body_json(&resp)["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap().to_string())
            .collect();
        assert!(names.contains(&"whoami".to_string()), "{names:?}");

        let resp = controller
            .handle_request(authed_post(
                r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"whoami","arguments":{}}}"#,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status, 200);
        let body = body_json(&resp);
        let text = body["result"]["content"][0]["text"].as_str().unwrap();
        assert_eq!(text, "api_token|mcp:read");
    }

    #[tokio::test]
    async fn from_service_controller_refuses_bad_credentials_origin_and_host() {
        let config = McpConfig::new(
            McpAuthConfig::api_token(
                ApiTokenAuth::new().add_token_with_scopes("secret-token", ["mcp:read"]),
            )
            .allow_init_unauthenticated(false),
        )
        .with_allowed_origins(["https://ok.example"])
        .with_allowed_hosts(["ok.example"]);
        let controller = McpController::from_service(
            McpService::with_config(config).with_tool_provider(Arc::new(WhoAmIProvider)),
        );
        let list = r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#;

        let req = post_request(list);
        assert_eq!(controller.handle_request(req).await.unwrap().status, 401);

        let mut req = post_request(list);
        req.headers
            .insert("Authorization", "Bearer wrong".to_string());
        assert_eq!(controller.handle_request(req).await.unwrap().status, 401);

        let mut req = authed_post(list);
        req.headers
            .insert("Origin", "https://evil.example".to_string());
        req.headers.insert("Host", "ok.example".to_string());
        match controller.handle_request(req).await {
            Err(Error::Forbidden(_)) => {}
            other => panic!("expected Forbidden for Origin, got {other:?}"),
        }

        let mut req = authed_post(list);
        req.headers.insert("Host", "evil.example".to_string());
        match controller.handle_request(req).await {
            Err(Error::Forbidden(_)) => {}
            other => panic!("expected Forbidden for Host, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn from_service_impl_from_matches_from_service() {
        let service = McpService::with_config(McpConfig::new(McpAuthConfig::insecure_none()))
            .with_tool_provider(Arc::new(DynToolProvider));
        let controller: McpController = service.into();
        let resp = controller
            .handle_request(post_request(
                r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"dyn_tool","arguments":{}}}"#,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status, 200);
        assert!(body_json(&resp)["result"].is_object());
    }

    #[tokio::test]
    async fn rejected_key_in_custom_header_is_invalid_token() {
        let config = McpConfig::new(
            McpAuthConfig::api_token(
                ApiTokenAuth::new()
                    .with_tokens(vec!["k"])
                    .with_header("X-API-Key")
                    .with_prefix(""),
            )
            .allow_init_unauthenticated(false),
        );
        let controller = McpController::with_config(config);
        let mut req = post_request(INIT);
        req.headers.insert("X-API-Key", "wrong".to_string());
        let resp = controller.handle_request(req).await.unwrap();
        assert_eq!(resp.status, 401);
        assert_eq!(www_authenticate(&resp), r#"Bearer error="invalid_token""#);
    }

    #[tokio::test]
    async fn get_authenticator_internal_error_is_generic_500() {
        let controller = McpController::with_config(McpConfig::new(
            McpAuthConfig::custom(Arc::new(BrokenAuth)).allow_init_unauthenticated(false),
        ));
        let err = controller
            .handle_list_tools(get_request("/mcp/tools"))
            .await
            .unwrap_err();
        assert_eq!(err.status_code(), 500);
        assert!(!err.to_string().contains("db down"), "{err}");
    }

    #[tokio::test]
    async fn metadata_is_mounted_at_the_advertised_nested_path() {
        use crate::McpRouterExt;
        let config = token_config().with_resource_metadata(ProtectedResourceMetadata::new(
            "http://localhost/v1/mcp",
            "http://localhost",
        ));
        assert_eq!(
            config.resource_metadata_url().unwrap(),
            "http://localhost/.well-known/oauth-protected-resource/v1/mcp"
        );
        let router = armature_core::routing::Router::new().with_mcp_config(config);
        for path in [
            "/.well-known/oauth-protected-resource",
            "/.well-known/oauth-protected-resource/mcp",
            "/.well-known/oauth-protected-resource/v1/mcp",
        ] {
            let resp = router.route(get_request(path)).await.unwrap();
            assert_eq!(resp.status, 200, "{path}");
        }
    }
}
