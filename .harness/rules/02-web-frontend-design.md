# Web, Frontend & UI/UX Design Rules
> Distilled from top-starred repos: `anthropics/skills`, `vercel-labs/agent-skills`, `nextlevelbuilder/ui-ux-pro-max-skill`, `Leonxlnx/taste-skill`, `pbakaus/impeccable`, `addyosmani/agent-skills`, `google-labs-code/stitch-skills`, `microsoft/playwright-cli`, `antfu/skills`, `cloudflare/skills`, `supabase/agent-skills`.

1. **Intentional Visual Design (No AI Slop)**: Define cohesive design tokens (color palette, typography pairing, spacing scale, light/dark surfaces, elevation) via CSS variables or Tailwind tokens before building views. Avoid generic purple-gradient boilerplate and unwired placeholders.
2. **Accessibility (WCAG 2.2 AA)**: Use semantic HTML landmarks, keyboard navigation, visible `focus-visible` states, `aria-label` on icon-only controls, proper form `<label>` bindings, and sufficient color contrast.
3. **React & Next.js Performance (Vercel Rules)**:
   - Eliminate async request waterfalls (`Promise.all` for independent fetches).
   - Keep bundle size lean; avoid heavy barrel imports and push interactivity to leaf client components (`'use client'` only where needed).
   - Compose flexible APIs (compound components / slots) instead of boolean prop explosion; avoid unnecessary `useEffect` derived state.
4. **Responsive Layout & State Coverage**: Verify layouts across desktop and mobile viewports. Handle loading, empty, error, and optimistic/disabled states on every async action.
5. **Backend, Auth & Database Safety**:
   - Enforce Row-Level Security (RLS) on Supabase/Postgres tables and never expose service-role secrets to clients.
   - Validate all external inputs strictly at API boundaries (Zod/Pydantic) and use parameterized queries.
6. **Live E2E & Browser Verification**: For UI/web features, boot the dev server, execute real Playwright/browser checks verifying interactive flows, assert zero uncaught `console.error` / `pageerror`, and inspect visual output.
