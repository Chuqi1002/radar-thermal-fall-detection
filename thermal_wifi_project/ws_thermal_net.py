#!/usr/bin/env python3
"""Network helpers for the Waveshare ESP32 thermal camera stream."""

import select
import socket
import struct
import time
from pathlib import Path


WIDTH = 80
HEIGHT = 62
NPIX = WIDTH * HEIGHT
FRAME_BYTES = NPIX * 2
DEFAULT_PORT = 3333
MARKER = b"   #"
GET_SINGLE_FRAME = 0x01
CONTINUOUS_STREAM = 0x02
STOP_CAPTURE = 0x00


class ThermalStreamError(Exception):
    """Raised when the network stream cannot be parsed as thermal frames."""


def connect_tcp(host, port=DEFAULT_PORT, timeout=5.0):
    sock = socket.create_connection((host, port), timeout=timeout)
    sock.setblocking(False)
    return sock


def raw_to_celsius(values_raw):
    return [v / 10.0 - 273.15 for v in values_raw]


def write_pgm(path, values_c):
    lo = min(values_c)
    hi = max(values_c)
    span = max(hi - lo, 0.1)
    pixels = bytearray()
    for value in values_c:
        scaled = int((value - lo) * 255.0 / span)
        pixels.append(max(0, min(255, scaled)))

    with Path(path).open("wb") as f:
        f.write(f"P5\n{WIDTH} {HEIGHT}\n255\n".encode("ascii"))
        f.write(pixels)


def packet_checksum(payload):
    return sum(payload) & 0xFFFF


def build_command(body):
    body_bytes = body.encode("ascii")
    length = f"{len(body_bytes) + 4:04X}".encode("ascii")
    checksum = f"{packet_checksum(length + body_bytes):04X}".encode("ascii")
    return b"   #" + length + body_bytes + checksum


def build_wreg(reg, value):
    return build_command(f"WREG{reg:02X}{value:02X}")


def build_rreg(reg):
    return build_command(f"RREG{reg:02X}")


class ThermalFrameReader:
    """Read 80x62 uint16 thermal frames from a TCP stream."""

    def __init__(self, sock, mode="auto", verbose=False, raw_output_path=""):
        if mode not in ("auto", "gfra", "raw_u16"):
            raise ValueError(f"unsupported mode: {mode}")
        self.sock = sock
        self.mode = mode
        self.verbose = verbose
        self.raw_output_path = raw_output_path
        self.buffer = bytearray()
        self.first_bytes = bytearray()
        self.bytes_received = 0
        self.detected_mode = None

    def _recv_some(self, timeout):
        r, _, _ = select.select([self.sock], [], [], timeout)
        if not r:
            return False
        chunk = self.sock.recv(65536)
        if not chunk:
            raise ThermalStreamError("TCP connection closed")
        self.bytes_received += len(chunk)
        if len(self.first_bytes) < 256:
            need = 256 - len(self.first_bytes)
            self.first_bytes.extend(chunk[:need])
        if self.raw_output_path:
            with Path(self.raw_output_path).open("ab") as f:
                f.write(chunk)
        self.buffer.extend(chunk)
        return True

    def _fill_until(self, predicate, timeout):
        end = time.time() + timeout
        while not predicate():
            left = end - time.time()
            if left <= 0:
                return False
            self._recv_some(left)
        return True

    def _pop_raw_frame(self, timeout):
        ok = self._fill_until(lambda: len(self.buffer) >= FRAME_BYTES, timeout)
        if not ok:
            raise TimeoutError(f"raw frame timeout: have {len(self.buffer)} bytes")
        payload = bytes(self.buffer[:FRAME_BYTES])
        del self.buffer[:FRAME_BYTES]
        return [x[0] for x in struct.iter_unpack("<H", payload)]

    def _try_pop_gfra(self):
        pos = self.buffer.find(MARKER)
        if pos < 0:
            if len(self.buffer) > len(MARKER):
                del self.buffer[:-len(MARKER)]
            return None
        if pos > 0:
            del self.buffer[:pos]
        if len(self.buffer) < 8:
            return None

        length_bytes = bytes(self.buffer[4:8])
        try:
            packet_len = int(length_bytes.decode("ascii"), 16)
        except ValueError:
            del self.buffer[0]
            return None

        total_len = 4 + 4 + packet_len
        if packet_len < 8:
            del self.buffer[0]
            return None
        if len(self.buffer) < total_len:
            return None

        packet = bytes(self.buffer[:total_len])
        del self.buffer[:total_len]

        cmd = packet[8:12]
        data_len = packet_len - 8
        data = packet[12:12 + data_len]
        checksum = packet[12 + data_len:12 + data_len + 4]

        if self.verbose:
            print(f"packet cmd={cmd.decode(errors='replace')} data_len={len(data)}")

            try:
                received = int(checksum.decode("ascii"), 16)
                calculated = (sum(length_bytes) + sum(cmd) + sum(data)) & 0xFFFF
                # The vendor firmware's GFRA checksum is consistently offset
                # from the command ACK checksum formula, so do not warn on
                # valid-looking thermal frames.
                if cmd != b"GFRA" and received != calculated and self.verbose:
                    print(f"checksum mismatch: recv={received:04X} calc={calculated:04X}")
            except ValueError:
                if self.verbose:
                    print("checksum is not ASCII hex")

        if cmd != b"GFRA":
            return False

        payload = data[-FRAME_BYTES:]
        if len(payload) != FRAME_BYTES:
            raise ThermalStreamError(f"bad GFRA payload length: {len(payload)}")
        return [x[0] for x in struct.iter_unpack("<H", payload)]

    def _pop_gfra_frame(self, timeout):
        end = time.time() + timeout
        while time.time() < end:
            parsed = self._try_pop_gfra()
            if parsed is None:
                self._recv_some(max(0.05, end - time.time()))
                continue
            if parsed is False:
                continue
            return parsed
        raise TimeoutError(f"GFRA frame timeout: buffered={len(self.buffer)} bytes")

    def _pop_packet(self, wanted=None, timeout=3.0):
        end = time.time() + timeout
        while time.time() < end:
            pos = self.buffer.find(MARKER)
            if pos < 0:
                if len(self.buffer) > len(MARKER):
                    del self.buffer[:-len(MARKER)]
                self._recv_some(max(0.05, end - time.time()))
                continue
            if pos > 0:
                del self.buffer[:pos]
            if len(self.buffer) < 12:
                self._recv_some(max(0.05, end - time.time()))
                continue

            length_bytes = bytes(self.buffer[4:8])
            try:
                packet_len = int(length_bytes.decode("ascii"), 16)
            except ValueError:
                del self.buffer[0]
                continue

            total_len = 4 + 4 + packet_len
            if len(self.buffer) < total_len:
                self._recv_some(max(0.05, end - time.time()))
                continue

            packet = bytes(self.buffer[:total_len])
            del self.buffer[:total_len]
            cmd = packet[8:12].decode("ascii", errors="replace")
            data_len = packet_len - 8
            data = packet[12:12 + data_len]
            checksum = packet[12 + data_len:12 + data_len + 4]

            if self.verbose:
                print(f"packet cmd={cmd} data_len={len(data)}")

            if wanted is None or cmd == wanted:
                return cmd, data, checksum

        raise TimeoutError(f"packet timeout: wanted={wanted!r}, buffered={len(self.buffer)} bytes")

    def _detect_mode(self, timeout):
        if self.mode != "auto":
            self.detected_mode = self.mode
            return self.detected_mode

        end = time.time() + timeout
        while time.time() < end and len(self.buffer) < max(1024, FRAME_BYTES):
            self._recv_some(max(0.05, end - time.time()))
            if MARKER in self.buffer:
                self.detected_mode = "gfra"
                return self.detected_mode

        self.detected_mode = "raw_u16"
        return self.detected_mode

    def next_frame(self, timeout=3.0):
        mode = self.detected_mode or self._detect_mode(timeout)
        if mode == "gfra":
            return self._pop_gfra_frame(timeout)
        if mode == "raw_u16":
            return self._pop_raw_frame(timeout)
        raise ThermalStreamError(f"unsupported detected mode: {mode}")

    def send_wreg(self, reg, value, wait_ack=True, timeout=3.0):
        self.sock.sendall(build_wreg(reg, value))
        if wait_ack:
            return self._pop_packet("WREG", timeout=timeout)
        return None

    def start_continuous(self, timeout=3.0):
        return self.send_wreg(0xB1, CONTINUOUS_STREAM, timeout=timeout)

    def stop_capture(self, timeout=1.0):
        return self.send_wreg(0xB1, STOP_CAPTURE, timeout=timeout)

    def drain_available(self, keep_last_bytes=FRAME_BYTES * 2):
        while True:
            r, _, _ = select.select([self.sock], [], [], 0)
            if not r:
                break
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ThermalStreamError("TCP connection closed")
            self.buffer.extend(chunk)
        if self.detected_mode == "raw_u16" and len(self.buffer) > keep_last_bytes:
            extra = len(self.buffer) - keep_last_bytes
            extra -= extra % FRAME_BYTES
            if extra > 0:
                del self.buffer[:extra]
