const { app, BrowserWindow, dialog, ipcMain, Menu, shell } = require("electron");
const { spawn, execFile } = require("child_process");
const fs = require("fs");
const http = require("http");
const net = require("net");
const path = require("path");

let mainWindow = null;
let backendProc = null;
let backendPort = null;

// Enforce single desktop instance
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
  process.exit(0);
}

app.on("second-instance", () => {
  if (mainWindow) {
    if (mainWindow.isMinimized()) mainWindow.restore();
    mainWindow.focus();
  }
});

function findFreePort() {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.unref();
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      server.close(() => resolve(addr.port));
    });
  });
}

function waitForBackend(url, timeoutMs = 25000) {
  const start = Date.now();
  return new Promise((resolve, reject) => {
    const probe = () => {
      const req = http.get(url, (res) => {
        res.resume();
        if (res.statusCode && res.statusCode < 500) {
          resolve();
        } else {
          retry();
        }
      });
      req.on("error", retry);
      req.setTimeout(1500, () => {
        req.destroy();
        retry();
      });
    };
    const retry = () => {
      if (Date.now() - start > timeoutMs) {
        reject(new Error("Không khởi động được backend Python nội bộ (timeout)."));
      } else {
        setTimeout(probe, 300);
      }
    };
    probe();
  });
}

function resolveBackendCommand(port, dataDir) {
  const exeName = process.platform === "win32" ? "harness-backend.exe" : "harness-backend";
  const packagedBin = path.join(process.resourcesPath || "", "backend", exeName);
  const args = ["--host", "127.0.0.1", "--port", String(port), "--data-dir", dataDir];

  if (app.isPackaged && fs.existsSync(packagedBin)) {
    return { cmd: packagedBin, args, cwd: dataDir };
  }

  // Dev fallback: run PyInstaller bundle if built locally, else repo .venv Python
  const localBin = path.join(__dirname, "resources", "backend", exeName);
  if (fs.existsSync(localBin)) {
    return { cmd: localBin, args, cwd: dataDir };
  }

  const repoRoot = path.resolve(__dirname, "..", "..");
  const venvPy =
    process.platform === "win32"
      ? path.join(repoRoot, ".venv", "Scripts", "python.exe")
      : path.join(repoRoot, ".venv", "bin", "python");
  const pythonCmd = fs.existsSync(venvPy) ? venvPy : "python3";
  return {
    cmd: pythonCmd,
    args: ["-m", "harness.desktop_backend", ...args],
    cwd: repoRoot,
  };
}

function stopBackend() {
  if (!backendProc || backendProc.killed) return;
  const pid = backendProc.pid;
  backendProc = null;
  if (process.platform === "win32" && pid) {
    execFile("taskkill", ["/F", "/T", "/PID", String(pid)], () => {});
  } else if (pid) {
    try {
      process.kill(-pid, "SIGTERM");
    } catch {
      try {
        process.kill(pid, "SIGTERM");
      } catch {}
    }
  }
}

function createWindow(targetUrl) {
  const iconPath = path.join(__dirname, "build", process.platform === "win32" ? "icon.ico" : "icon.png");
  mainWindow = new BrowserWindow({
    width: 1360,
    height: 860,
    minWidth: 940,
    minHeight: 620,
    title: "Caltra",
    icon: fs.existsSync(iconPath) ? iconPath : undefined,
    backgroundColor: "#f6f8fb",
    show: false,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  // Hide default Windows/Linux menu bar for a clean modern app frame
  Menu.setApplicationMenu(null);

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith("https://") || url.startsWith("http://")) {
      if (!url.startsWith(`http://127.0.0.1:${backendPort}`)) {
        shell.openExternal(url);
        return { action: "deny" };
      }
    }
    return { action: "allow" };
  });

  mainWindow.once("ready-to-show", () => mainWindow.show());
  mainWindow.on("closed", () => {
    mainWindow = null;
  });
  mainWindow.loadURL(targetUrl);
}

ipcMain.handle("desktop:pick-folder", async () => {
  const res = await dialog.showOpenDialog(mainWindow, {
    title: "Chọn thư mục Workspace dự án",
    properties: ["openDirectory", "createDirectory"],
  });
  if (res.canceled || !res.filePaths.length) return null;
  return res.filePaths[0];
});

app.whenReady().then(async () => {
  try {
    backendPort = await findFreePort();
    const dataDir = path.join(app.getPath("userData"), "studio");
    fs.mkdirSync(dataDir, { recursive: true });

    const { cmd, args, cwd } = resolveBackendCommand(backendPort, dataDir);
    backendProc = spawn(cmd, args, {
      cwd,
      stdio: "ignore",
      detached: process.platform !== "win32",
      windowsHide: true,
    });

    backendProc.on("exit", () => {
      backendProc = null;
    });

    const url = `http://127.0.0.1:${backendPort}`;
    await waitForBackend(`${url}/api/state`, 30000);
    createWindow(url);
  } catch (err) {
    dialog.showErrorBox("Lỗi khởi động Caltra", String(err.message || err));
    stopBackend();
    app.quit();
  }
});

app.on("before-quit", () => {
  stopBackend();
});

app.on("window-all-closed", () => {
  stopBackend();
  if (process.platform !== "darwin") {
    app.quit();
  }
});
