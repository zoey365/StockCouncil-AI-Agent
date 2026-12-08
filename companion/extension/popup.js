const endpoint = "http://127.0.0.1:8765/events";
const status = document.getElementById("status");
const tokenInput = document.getElementById("token");
chrome.storage.session.get("bridgeToken").then(value => {tokenInput.value = value.bridgeToken || "";});
document.getElementById("forget").addEventListener("click", async () => {
  await chrome.storage.session.remove("bridgeToken");
  tokenInput.value = "";
  status.textContent = "已断开。本地桥接关闭后会清空事件。";
});
document.getElementById("record").addEventListener("click", async event => {
  event.target.disabled = true;
  try {
    if (!document.getElementById("consent").checked) throw new Error("请先确认仅记录公开股票页。");
    const token = tokenInput.value.trim();
    if (!token) throw new Error("请先填写本次桥接配对码。");
    const [tab] = await chrome.tabs.query({active: true, currentWindow: true});
    const page = publicPage(tab.url || "");
    const response = await fetch(endpoint, {
      method: "POST", headers: {"Content-Type": "application/json", "Authorization": `Bearer ${token}`},
      credentials: "omit", cache: "no-store", signal: AbortSignal.timeout(5000),
      body: JSON.stringify({kind: "page_view", code: page.code, url: page.url, event_id: crypto.randomUUID()})
    });
    if (!response.ok) throw new Error(response.status === 401 ? "配对码无效，请从桥接启动窗口重新复制。" : "桥接拒绝了该事件。");
    const result = await response.json();
    await chrome.storage.session.set({bridgeToken: token});
    status.textContent = result.status === "recorded" ? `已记录 ${page.code}。你可以在独立伴侣页查看并自行选择反思。` : "重复点击未增加记录。";
    document.getElementById("consent").checked = false;
  } catch (error) {
    status.textContent = error instanceof TypeError || error.name === "TimeoutError" ? "未连接本机桥接，请先启动 bridge.py。" : error.message;
  } finally {event.target.disabled = false;}
});
