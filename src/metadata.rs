//! OAuth 2.0 Protected Resource Metadata (RFC 9728).
//!
//! An MCP server that accepts OAuth access tokens advertises which
//! authorization server(s) issue them through a well-known document, and
//! points unauthenticated clients at it from the `WWW-Authenticate` header of
//! its `401` responses. Configure it with
//! [`McpConfig::with_resource_metadata`](crate::McpConfig::with_resource_metadata).

use serde::Serialize;

/// The JSON document served at
/// `/.well-known/oauth-protected-resource[/<path>]` (RFC 9728 §2).
///
/// ```
/// use armature_mcp::ProtectedResourceMetadata;
///
/// let meta = ProtectedResourceMetadata::new("https://api.example.com/mcp", "https://auth.example.com")
///     .with_scopes(["mcp:read", "mcp:write"])
///     .with_resource_name("Example MCP");
/// assert_eq!(meta.bearer_methods_supported, ["header"]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ProtectedResourceMetadata {
    /// The protected resource's identifier (the MCP endpoint URL).
    pub resource: String,
    /// Authorization servers that issue tokens for this resource.
    pub authorization_servers: Vec<String>,
    /// Scopes the resource understands. Omitted from the JSON when empty.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub scopes_supported: Vec<String>,
    /// How a bearer token may be presented (`header`).
    pub bearer_methods_supported: Vec<String>,
    /// Human-readable resource name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_name: Option<String>,
    /// URL of human-readable documentation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_documentation: Option<String>,
}

impl ProtectedResourceMetadata {
    /// Metadata for `resource`, trusting a single authorization server.
    /// Bearer tokens are accepted in the `Authorization` header only.
    pub fn new(resource: impl Into<String>, authorization_server: impl Into<String>) -> Self {
        Self {
            resource: resource.into(),
            authorization_servers: vec![authorization_server.into()],
            scopes_supported: Vec::new(),
            bearer_methods_supported: vec!["header".to_string()],
            resource_name: None,
            resource_documentation: None,
        }
    }

    /// Scopes the resource understands. Replaces the current list.
    pub fn with_scopes<I, S>(mut self, scopes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.scopes_supported = scopes.into_iter().map(Into::into).collect();
        self
    }

    /// Human-readable resource name.
    pub fn with_resource_name(mut self, name: impl Into<String>) -> Self {
        self.resource_name = Some(name.into());
        self
    }

    /// URL of human-readable documentation.
    pub fn with_documentation(mut self, url: impl Into<String>) -> Self {
        self.resource_documentation = Some(url.into());
        self
    }

    /// Where this document is served (RFC 9728 §3.1): the well-known segment
    /// is inserted between the resource's origin and its path, e.g.
    /// `https://api.example.com/mcp` →
    /// `https://api.example.com/.well-known/oauth-protected-resource/mcp`.
    pub fn well_known_url(&self) -> String {
        let origin = match self.resource.split_once("://") {
            Some((scheme, rest)) => {
                let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
                format!("{scheme}://{}", &rest[..end])
            }
            None => self.resource.clone(),
        };
        format!("{origin}{}", self.well_known_path())
    }

    /// The path component of [`Self::well_known_url`]:
    /// `/.well-known/oauth-protected-resource{resource path}`.
    pub fn well_known_path(&self) -> String {
        let path = match self.resource.split_once("://") {
            Some((_, rest)) => {
                let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
                rest[end..].split(['?', '#']).next().unwrap_or_default()
            }
            None => "",
        };
        format!(
            "/.well-known/oauth-protected-resource{}",
            path.trim_end_matches('/')
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn well_known_url_inserts_segment_before_path() {
        let m = ProtectedResourceMetadata::new("https://api.example.com/mcp", "https://a");
        assert_eq!(
            m.well_known_url(),
            "https://api.example.com/.well-known/oauth-protected-resource/mcp"
        );
    }

    #[test]
    fn well_known_url_without_path_or_with_port() {
        let m = ProtectedResourceMetadata::new("http://localhost:8080", "https://a");
        assert_eq!(
            m.well_known_url(),
            "http://localhost:8080/.well-known/oauth-protected-resource"
        );
        let m = ProtectedResourceMetadata::new("http://localhost:8080/a/b/", "https://a");
        assert_eq!(
            m.well_known_url(),
            "http://localhost:8080/.well-known/oauth-protected-resource/a/b"
        );
    }
}
