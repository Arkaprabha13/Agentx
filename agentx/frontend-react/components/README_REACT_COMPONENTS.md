# AgentX React Components (Reference)

These components implement the requested React flow using `@supabase/auth-ui-react`.

## AuthGateway.tsx

```tsx
import React from "react";
import { Auth } from "@supabase/auth-ui-react";
import { ThemeSupa } from "@supabase/auth-ui-shared";
import type { SupabaseClient } from "@supabase/supabase-js";

type AuthGatewayProps = {
  supabase: SupabaseClient;
};

export function AuthGateway({ supabase }: AuthGatewayProps) {
  return (
    <div style={{ minHeight: "100vh", display: "grid", placeItems: "center", background: "#0b1420" }}>
      <div style={{ width: "min(420px, 92vw)", padding: 20, borderRadius: 12, border: "1px solid #2f5078", background: "#122844" }}>
        <h2 style={{ marginTop: 0, color: "#edf5ff" }}>Sign In to AgentX</h2>
        <p style={{ color: "#c4d9f6", marginTop: 0 }}>
          Continue your free trial and access your private legal thread history.
        </p>
        <Auth
          supabaseClient={supabase}
          appearance={{ theme: ThemeSupa }}
          providers={[]}
          view="sign_in"
          showLinks={true}
          theme="dark"
        />
      </div>
    </div>
  );
}
```

## CreditStatusBadge.tsx

```tsx
import React from "react";

type CreditStatusBadgeProps = {
  role: "admin" | "user";
  credits: number;
};

export function CreditStatusBadge({ role, credits }: CreditStatusBadgeProps) {
  let label = "⚡ 1 Task Remaining";
  if (role === "admin") label = "🛠️ Admin";
  else if (credits <= 0) label = "⛔ Out of Credits";
  else label = `⚡ ${credits} Task Remaining`;

  return (
    <span
      style={{
        display: "inline-flex",
        alignItems: "center",
        borderRadius: 999,
        border: "1px solid #3a608f",
        background: "#1f3d63",
        color: "#dbe9ff",
        fontWeight: 700,
        fontSize: 12,
        padding: "4px 12px",
      }}
    >
      {label}
    </span>
  );
}
```

## QuotaExceededModal.tsx

```tsx
import React from "react";

type QuotaExceededModalProps = {
  open: boolean;
  onClose: () => void;
};

export function QuotaExceededModal({ open, onClose }: QuotaExceededModalProps) {
  if (!open) return null;

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(2, 9, 18, 0.72)",
        display: "grid",
        placeItems: "center",
        padding: 16,
        zIndex: 60,
      }}
    >
      <div
        style={{
          width: "min(520px, 100%)",
          borderRadius: 16,
          border: "1px solid #3a608f",
          background: "#132b46",
          color: "#edf5ff",
          padding: 20,
        }}
      >
        <h3 style={{ marginTop: 0, fontSize: 24 }}>Free Trial Completed</h3>
        <p style={{ color: "#c4d9f6", lineHeight: 1.6 }}>
          You have successfully used your free document analysis. To unlock unlimited access and premium models,
          please contact our team to upgrade your account.
        </p>
        <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
          <a
            href="mailto:arkaofficial13@gmail.com?subject=AgentX%20Pro%20Upgrade"
            style={{
              display: "inline-flex",
              alignItems: "center",
              justifyContent: "center",
              textDecoration: "none",
              borderRadius: 10,
              padding: "10px 14px",
              color: "white",
              fontWeight: 700,
              background: "linear-gradient(135deg, #0ea5e9, #2563eb)",
            }}
          >
            Contact Sales
          </a>
          <button
            onClick={onClose}
            style={{
              borderRadius: 10,
              padding: "10px 14px",
              color: "white",
              fontWeight: 700,
              border: "1px solid #3f6798",
              background: "#1f3f66",
              cursor: "pointer",
            }}
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
```
