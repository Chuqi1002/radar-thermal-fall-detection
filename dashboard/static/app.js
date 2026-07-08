const $ = (id) => document.getElementById(id);

function fmtAge(ts) {
  if (!ts) return "未收到";
  const age = Math.max(0, Math.round(Date.now() / 1000 - ts));
  if (age < 2) return "刚刚";
  if (age < 60) return `${age} 秒前`;
  return `${Math.round(age / 60)} 分钟前`;
}

function fmtTime(ts) {
  if (!ts) return "--";
  return new Date(ts * 1000).toLocaleTimeString("zh-CN", { hour12: false });
}

function setText(id, value) {
  $(id).textContent = value ?? "--";
}

function updateHero(fusion) {
  const level = (fusion.level || "unknown").toLowerCase();
  const hero = $("hero");
  hero.className = `hero ${level}`;
  setText("fusion-label", fusion.label || "等待数据");
  setText("fusion-reason", fusion.reason || "还没有收到传感器状态");
  setText("fusion-level", fusion.level || "UNKNOWN");
  setText("fusion-time", fmtTime(fusion.updated_at));
}

function updateConnection(system) {
  const connected = Boolean(system.mqtt_connected);
  $("mqtt-dot").classList.toggle("on", connected);
  setText("mqtt-text", connected ? `MQTT 已连接 (${system.mqtt_mode})` : "MQTT 未连接");
}

function updateSensors(data) {
  setText("radar-person", data.radar.person);
  setText("radar-fall", data.radar.fall);
  setText("radar-seen", fmtAge(data.radar.last_seen));

  setText("thermal-posture", data.thermal.posture);
  setText(
    "thermal-confidence",
    data.thermal.confidence === null || data.thermal.confidence === undefined
      ? "--"
      : Number(data.thermal.confidence).toFixed(2)
  );
  setText("thermal-seen", fmtAge(data.thermal.last_seen));
}

function updateEvents(events) {
  setText("event-count", `${events.length} 条`);
  const box = $("events");
  box.innerHTML = "";
  for (const event of events) {
    const row = document.createElement("div");
    row.className = `event ${event.level || ""}`;
    row.innerHTML = `
      <span>${event.time}</span>
      <span class="event-source">${event.source}</span>
      <span>${event.message}</span>
    `;
    box.appendChild(row);
  }
}

async function refresh() {
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    const data = await res.json();
    updateHero(data.fusion);
    updateConnection(data.system);
    updateSensors(data);
    updateEvents(data.events || []);
  } catch (err) {
    $("mqtt-dot").classList.remove("on");
    setText("mqtt-text", "网页服务连接异常");
  }
}

refresh();
setInterval(refresh, 1000);
