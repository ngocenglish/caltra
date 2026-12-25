// Minimal, strict context-isolated preload bridge (never expose Node APIs directly to renderer)
const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("harnessDesktop", {
  isDesktop: true,
  platform: process.platform,
  pickFolder: () => ipcRenderer.invoke("desktop:pick-folder"),
});
