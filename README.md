# AI Agent Harness Engine — Full Anthropic Harness Engineering Edition

Framework & CLI độc lập bằng Python hiện thực hoá **đầy đủ 100% hệ sinh thái Harness Engineering của Anthropic**, tổng hợp từ 4 công trình nghiên cứu kỹ thuật cốt lõi của Anthropic:

1. ***Effective Harnesses for Long-Running Agents*** (Initializer + Shift-Change Coding Loop + `feature_list.json` + `progress.md` + Git Checkpoints + Browser E2E Verification)
2. ***Harness Design for Long-Running Application Development*** (Đàm phán **Sprint Contract hai chiều** Generator ↔ Evaluator + **5D Hard-Floor Rubric** + Calibration Few-Shot + Playwright Evaluator)
3. ***Scaling Managed Agents: Decoupling the Brain from the Hands*** (Tách 3 tầng **Brain – Hands – Durable Session Event Log** + Lọc API Keys khỏi môi trường shell con + Replay khôi phục phiên + Telemetry chi phí USD)
4. ***Building Effective Agents*** & **Claude Code Architecture** (5 Workflow Patterns: *ComplexityRouter*, *PromptChain*, *ParallelSectioning*, *Multi-Judge Voting*, *Evaluator-Optimizer* + **Lifecycle Hooks** `PreToolUse`/`PostToolUse` + `HARNESS.md`/`CLAUDE.md` + `delegate_subagent` + **Native MCP Client** + **Extended Thinking** + **Parallel Git Worktrees**)

$$\text{Agent} = \text{Brain (Model + Extended Thinking)} + \text{Hands (Scrubbed Sandbox + DevServer + MCP/Playwright)} + \text{Session Plane (Durable Log + Out-of-Context Memory)}$$

---

## 1. Sơ đồ Kiến trúc Tổng thể

```
User Goal + HARNESS.md / CLAUDE.md (.harness/rules/*.md)
   │
   ▼
[1. PLANNER AGENT] (Read-only + Extended Thinking + Explorer Subagent)
   ├──> .harness/spec.md
   └──> .harness/feature_list.json (Gắn nhãn complexity + dependencies, mặc định "failing")
   │
   ▼
[2. INITIALIZER AGENT] (Fresh context)
   ├──> Scaffold dự án + Smoke test + chạy run_verification (exit_code = 0)
   └──> Git Root Checkpoint Commit
   │
   ▼
┌─────────── VÒNG LẶP SHIFT-CHANGE (TUẦN TỰ HOẶC SONG SONG TRÊN GIT WORKTREES) ───────────┐
│                                                                                         │
│  [2.5 BIDIRECTIONAL SPRINT CONTRACT NEGOTIATION]                                        │
│     Generator đề xuất kế hoạch code & test ──> Evaluator thẩm định & ký duyệt           │
│     └──> Lưu .harness/sprint_contract.json + Khóa bất biến feature_list.json            │
│                                                                                         │
│  [3. GENERATOR AGENT] (Fresh Context + ComplexityRouter chọn Fast/Frontier Model)       │
│     ├──> Công cụ: Jailed FS, Scrubbed Shell, DevServer, Playwright E2E, MCP, Subagents  │
│     ├──> Lifecycle Hooks: PreToolUse (exit 2 chặn lệnh) & PostToolUse (tự chạy linter)  │
│     ├──> Adaptive Context Compaction: Nén thông minh nếu phiên đơn chạm ngưỡng token    │
│     └──> Gọi submit_sprint bàn giao code + bằng chứng test                              │
│                                                                                         │
│  [4. ADVERSARIAL EVALUATOR / MULTI-JUDGE VOTING PANEL] (Fresh Context, Read-Only FS!)   │
│     ├──> Tự đọc source, tự bật start_dev_server + chạy browser_e2e_audit / pytest       │
│     └──> Chấm 5 chiều có ĐIỂM SÀN CỨNG (Hard Floors):                                   │
│          1. Functional Correctness   2. Acceptance Criteria   3. Verification Evidence  │
│          4. Code Quality & Safety    5. Product Depth & UX                              │
│            ├── ĐẠT TẤT CẢ SÀN ──> Cập nhật "passing" + Git Commit / Merge Worktree      │
│            └── RỚT BẤT KỲ SÀN ──> Ghi lỗi chi tiết để ca Generator mới tự phục hồi!     │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Chạy Desktop App (Windows, macOS, Linux) hoặc CLI

### Desktop App — **Caltra v0.5.0** (Electron + PyInstaller runtime)
- **Windows:** `apps/desktop/dist/Caltra-0.5.0-Setup-win-x64.exe` & `Caltra-0.5.0-Portable-win-x64.exe`
- **macOS:** `Caltra-0.5.0-mac-*.dmg` (tự động build qua GitHub Actions `macos-latest`)
- **Linux:** `Caltra-0.5.0-linux-*.AppImage` & `.deb` (tự động build qua GitHub Actions `ubuntu-latest`)

**Nâng cấp v0.4.1:**
- **Chat tương tác nhiều lượt + Human-in-the-Loop ApprovalGate:** Hỗ trợ chế độ `Chat` mặc định giữ ngữ cảnh hội thoại, đính kèm ảnh/tệp (upload, kéo-thả, dán Ctrl+V), phê duyệt tool (`Cho phép` / `Cho phép cả phiên` / `Từ chối`) và câu hỏi xác nhận `ask_user`.
- **Diff Viewer, Embedded Terminal & Kéo giãn 3 cột:** Xem unified diff tô màu `+`/`-`, chạy lệnh sandbox ngay trong tab `Terminal` của Inspector, kéo thanh ngăn cột trái/phải.
- **Dynamic Plugin System:** Bật/tắt 4 plugin tích hợp sẵn (`git-inspector`, `strict-security`, `ui-craft`, `test-first-tdd`) hoặc tạo plugin JSON tùy chỉnh tại `.harness/plugins/`.

Chạy ở chế độ dev Desktop trực tiếp từ source:
```bash
cd apps/desktop
npm install
npm start
```

Đóng gói Desktop App thủ công (Windows/macOS/Linux):
```bash
python scripts/generate_icons.py
python scripts/build_backend.py
cd apps/desktop
npm run dist:win   # hoặc dist:mac / dist:linux
```

*(Tự động phát hành cả 3 hệ điều hành khi đẩy tag `v*` lên GitHub nhờ workflow [.github/workflows/release-desktop.yml](.github/workflows/release-desktop.yml)).*

*(Ngoài ra vẫn giữ chế độ `harness web` và các lệnh CLI bên dưới nếu muốn chạy nhanh không mở vỏ Electron).*

Kiểm tra nhanh trạng thái & telemetry trên dòng lệnh:

```powershell
.\.venv\Scripts\Activate.ps1

# Xem bảng trạng thái Feature, Project Rules, Telemetry và lịch sử Git
harness status --workspace .\todo_app

# Xem chi tiết token, Extended Thinking tokens và chi phí USD từng phiên
harness telemetry --workspace .\todo_app
```

---

## 3. Các lệnh CLI & Tính năng Nâng cao

### Chạy dự án thực tế với Đa mô hình, Parallel Worktrees & Multi-Judge Voting
```powershell
# Tạo file harness.toml mẫu chứa đầy đủ cấu hình Roles, Hooks, Rubric Floors & MCP
harness init-config --force

# Chạy full pipeline với 2 Git Worktrees song song (-j 2) và hội đồng 3 giám khảo QA (--judges 3)
harness run "Xây dựng ứng dụng Web Todo bằng FastAPI + HTML/JS kèm pytest" `
  --workspace .\todo_app `
  --parallel 2 `
  --judges 3
```

### Điều khiển từng bước (Human-in-the-Loop) & Replay Session Log
```powershell
harness plan "Xây dựng thư viện Rate Limiter" -w .\limiter
harness bootstrap -w .\limiter
harness step -w .\limiter
harness evaluate -w .\limiter --feature F-001

# Kiểm tra & tái tạo trạng thái hội thoại từ Durable Event Log (.jsonl)
harness inspect-session .\todo_app\.harness\logs\<ten_file>.jsonl
```

### Tích hợp Quy tắc dự án (`HARNESS.md` / `CLAUDE.md`), Lifecycle Hooks & MCP (`@playwright/mcp`)
1. **Quy tắc dự án phân cấp:** Đặt file `HARNESS.md`, `CLAUDE.md`, hoặc `.harness/rules/*.md` trong thư mục dự án — Harness sẽ tự động nạp vào system prompt của mọi Agent.
2. **Lifecycle Hooks (`harness.toml`):**
   ```toml
   [[hooks]]
   event = "PostToolUse"
   matcher = "write_file|edit_file"
   command = "ruff check ."
   ```
   *(Nếu hook `PreToolUse` trả về mã thoát `2`, lời gọi công cụ sẽ bị chặn ngay lập tức và trả lý do về cho Model).*
3. **External MCP Servers (`harness.toml`):**
   ```toml
   [[mcp_servers]]
   name = "playwright"
   command = "npx"
   args = ["-y", "@playwright/mcp@latest", "--headless"]
   enabled = true
   ```

---

## 4. Ánh xạ Mã nguồn với Nghiên cứu của Anthropic

| Thành phần trong `c:\harness` | Nguyên lý Anthropic tương ứng |
| :--- | :--- |
| `src/harness/session/events.py` | **Managed Agents Session Plane:** Append-only event stream (`seq`), crash-recovery replay, USD cost telemetry |
| `src/harness/tools/shell.py` | **Managed Agents Hands Plane:** Lọc bỏ `*_API_KEY`/`*_SECRET` khỏi child env + quản lý `DevServerManager` |
| `src/harness/tools/browser.py` | **Playwright Evaluator:** Chạy Chromium headless bắt `console.error`, thao tác UI, chụp ảnh `.harness/screenshots/` |
| `src/harness/mcp/client.py` | **Model Context Protocol:** JSON-RPC 2.0 stdio client gắn mọi MCP server ngoài vào `ToolRegistry` |
| `src/harness/core/hooks.py` | **Claude Code Hooks:** `PreToolUse` (exit 2 block), `PostToolUse` (auto-lint), `PreSprint`, `PostSprint`, `OnStop` |
| `src/harness/core/compaction.py` | **Hybrid Context Strategy:** Nén các lượt tìm kiếm giữa ca khi chạm ngưỡng token + Reset 100% khi sang ca mới |
| `src/harness/memory/project_rules.py` | **Hierarchical Memory:** Tự động nạp `HARNESS.md`, `CLAUDE.md`, `AGENTS.md`, `.harness/rules/*.md` |
| `src/harness/tools/subagent.py` | **Orchestrator-Workers / Subagents:** Công cụ `delegate_subagent` (`explorer` / `verifier`) giữ sạch context chính |
| `src/harness/workflows/patterns.py` | **Building Effective Agents:** `ComplexityRouter`, `PromptChain`, `ParallelSectioning`, `ParallelVoting`, `EvaluatorOptimizer` |
| `src/harness/agents/roles.py` | **Sprint Contract Negotiation:** Đàm phán hai chiều Generator ↔ Evaluator trước khi viết code |
| `src/harness/orchestrator.py` | **5D Hard-Floor Rubric & Parallel Git Worktrees:** Chấm điểm sàn cứng 5 chiều & chạy song song nhiều nhánh worktree |
| `src/harness/web/secrets.py` | **Encrypted Secrets:** Mã hoá API keys qua Electron OS Keychain (`safeStorage`) / Windows DPAPI |
| `src/harness/tools/lsp_client.py` | **Multi-Language LSP Client:** Giao tiếp Language Server qua JSON-RPC 2.0 (`definition`, `hover`, `references`) |
| `src/harness/memory/auto_memory.py` | **Cross-Thread Auto-Memory:** Tự ghi nhớ sở thích & quy ước dự án vào `.harness/MEMORY.md` |
| `src/harness/evals/runner.py` | **Eval Harness:** Chạy benchmark `harness eval`, đo `pass@1`, chi phí & so sánh A/B |
| `src/harness/memory/repo_index.py` | **Repo Map & Hybrid Search:** Đồ thị symbol AST + PageRank + FTS5 BM25 + TF-IDF |
| `src/harness/mcp/client.py` | **Remote MCP + Stdio:** Hỗ trợ kết nối MCP qua Streamable HTTP/SSE & `Mcp-Session-Id` |
| `src/harness/llm/fallback.py` | **Provider Failover:** Circuit breaker tự chuyển provider/model khi lỗi API |
| `src/harness/session/otlp.py` | **Observability & OTLP:** Xuất span OpenTelemetry/HTTP JSON, đo TTFT, TPS & Cache Hit % |
| `src/harness/core/scheduler.py` | **Background Scheduler:** Đặt lịch tác vụ chạy nền định kỳ (`harness schedule` & Web API) |

---

## 5. Nâng cấp Caltra v0.7.0 (Enterprise Eval, Repo Map, Remote MCP, OTLP & OS Sandbox)

- **Eval Harness (`harness eval`):** Chấm `pass@1`, chi phí và thời gian trên bài test thực, so sánh hồi quy giữa các model/prompt (`--compare`).
- **Repo Map & Hybrid Search (`repo_map`, `semantic_search`):** Lập chỉ mục `.harness/repo_index.db` xếp hạng file bằng PageRank + tìm kiếm kết hợp BM25/TF-IDF.
- **Remote MCP HTTP/SSE, Failover & Hard Budget Cap:** Kết nối MCP từ xa, circuit breaker failover giữa nhiều model và dừng cứng theo trần USD/tokens.
- **OTLP & Live Analytics:** Theo dõi tỷ lệ Cache Hit %, TTFT (ms), TPS (tok/s) trên giao diện và xuất OTLP traces.
- **OS Sandbox không cần Docker, Hunk-level Diff & Scheduler:** Cô lập tiến trình bằng Seatbelt / bubblewrap / Windows Job Object, chấp nhận/bỏ từng hunk trong tab Diff và đặt lịch chạy định kỳ.

## 6. Nâng cấp Caltra v0.6.0 (Production Desktop & Frontier Agent)

- **CI Test Gate & Auto-Updater (`electron-updater`):** Kiểm thử `pytest` đa nền tảng trong `.github/workflows/ci.yml`, cổng kiểm thử trước khi phát hành `release-desktop.yml`, hỗ trợ Code Signing tùy chọn qua GitHub Secrets và tự kiểm tra/tải bản mới ngay trong ứng dụng Desktop.
- **Bảo mật OS Keychain / Windows DPAPI:** Tự động mã hóa và migrate API keys sang `.harness/secrets.json` (tách khỏi `.env` thuần).
- **Đa phương thức (Images + PDF + Drag & Drop / Paste):** Dán ảnh clipboard, kéo-thả PDF/tệp, gửi PDF native (`document` / `inlineData`) cho Anthropic/Gemini và trích xuất text cho model OpenAI-compatible.
- **Subagent Git Worktree cô lập & Parallel Fan-Out:** `delegate_subagent(subagent_type="worker", use_worktree=True, auto_merge=True)` và `delegate_parallel_subagents` (tối đa 4 task đồng thời).
- **Terminal PTY/VT100 & LSP Client đa ngôn ngữ:** Hỗ trợ PTY trên macOS/Linux, tín hiệu ngắt `^C`, resize WebSocket và công cụ `lsp_query`.
- **Auto-Memory xuyên phiên:** Trích xuất tự động quy ước, lưu workspace/global và quản lý trực tiếp trong tab Môi trường.

---

## 6. Giấy phép (License)

- Dự án **Caltra** được phát hành theo giấy phép **MIT License** — xem toàn văn tại [LICENSE](LICENSE).
- Danh sách giấy phép và ghi nhận các thư viện, font chữ mã nguồn mở đi kèm xem tại [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
