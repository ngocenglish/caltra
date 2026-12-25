# Windows & Desktop App Development Rules (WinUI 3, .NET MAUI, WPF, C#)
> Distilled from official repos: `microsoft/win-dev-skills`, `dotnet/skills`.

1. **Architecture & MVVM**:
   - Keep UI views (`.xaml` / `.razor` / frontend) strictly thin: code-behind handles only initialization/view lifecycle. Put state, commands, and validation in ViewModels (`CommunityToolkit.Mvvm` `[ObservableProperty]` / `[RelayCommand]`) wired via DI.
2. **Async & UI Thread Safety**:
   - Never block the UI dispatcher with `.Result`, `.Wait()`, or long synchronous I/O. Use `async`/`await` with `CancellationToken` and marshal UI updates safely to the dispatcher thread.
3. **Windows Native UX & Packaging**:
   - Follow Fluent Design / WinUI 3 conventions (navigation, Mica/Acrylic materials where appropriate, high-DPI scaling, keyboard accelerators, dark/light/high-contrast themes).
   - Keep packaging manifests (`Package.appxmanifest` / MSIX), app identity, and signing configs explicit and reproducible.
4. **Cross-Platform Desktop (.NET MAUI / Electron / Tauri)**:
   - Isolate OS-specific filesystem, registry, tray, and notification hooks behind clean platform interfaces.
   - For hybrid web-desktop apps (Electron/Tauri), enforce strict IPC allowlists, `contextIsolation: true`, `nodeIntegration: false`, and never expose raw Node/shell execution to untrusted renderer content.
5. **Testing & Verification**:
   - Run `dotnet build` / `dotnet test` (or `cargo test` / bundler build) with warnings treated carefully and verify startup + core UI flows cleanly.
