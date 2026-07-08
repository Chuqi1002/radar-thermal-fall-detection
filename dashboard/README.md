# 跌倒检测融合展示 Dashboard

这个页面用于展示 MR60FDA2 雷达、热成像模型和融合后的跌倒判断。

## 运行

建议在 ELF2 上运行，因为 MQTT broker 也在 ELF2 上。

```bash
cd /home/elf/radar_project/dashboard
python3 app.py --host 0.0.0.0 --port 8080 --mqtt-host 127.0.0.1 --mqtt-port 1883
```

然后在电脑浏览器打开：

```text
http://ELF2的IP:8080
```

例如：

```text
http://192.168.1.100:8080
```

如果电脑和 ELF2 都在手机热点里，则用 ELF2 的 `wlan0` 地址。

## 雷达输入

服务会自动订阅这些 MQTT 主题：

```text
radar/state/person
radar/state/fall
radar/binary_sensor/person_information/state
radar/binary_sensor/falling_information/state
```

当前 ESPHome 固件已经发布：

```text
radar/state/person  ON/OFF
radar/state/fall    ON/OFF
```

## 热成像输入

热成像模型可以二选一接入。

### 方式一：HTTP POST

```bash
curl -X POST http://127.0.0.1:8080/api/thermal \
  -H 'Content-Type: application/json' \
  -d '{"posture":"fallen","confidence":0.91}'
```

可用姿态：

```text
standing
sitting
falling
fallen
no_person
unknown
```

### 方式二：MQTT

发布到任意 `thermal/#` 主题即可，例如：

```bash
mosquitto_pub -h 127.0.0.1 -t thermal/state \
  -m '{"posture":"sitting","confidence":0.88}'
```

## 测试雷达假数据

```bash
curl -X POST http://127.0.0.1:8080/api/radar \
  -H 'Content-Type: application/json' \
  -d '{"person":"ON","fall":"OFF"}'
```

模拟确认跌倒：

```bash
curl -X POST http://127.0.0.1:8080/api/radar \
  -H 'Content-Type: application/json' \
  -d '{"person":"ON","fall":"ON"}'

curl -X POST http://127.0.0.1:8080/api/thermal \
  -H 'Content-Type: application/json' \
  -d '{"posture":"fallen","confidence":0.92}'
```

## 融合规则

- 雷达检测跌倒，并且热成像为 `falling` 或 `fallen`：确认跌倒
- 只有雷达或热成像一侧检测跌倒：疑似跌倒
- 雷达有人，热成像为站立或坐着：正常
- 数据不足：等待数据
