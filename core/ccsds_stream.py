import socket
import struct
import time


def compute_crc16(data: bytes) -> int:
    """CCSDS CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF)."""
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def encode_ccsds_sensor_frame(
    apid: int,
    seq_count: int,
    timestamp_ms: int,
    temp_deci_c: int,
    bus_mv: int,
    altitude_m: int,
) -> bytes:
    """Pack a 20-byte CCSDS frame matching sat-telemetry-link's C++ decoder."""
    ts_clamped = max(0, min(0xFFFFFFFF, int(timestamp_ms)))
    temp_clamped = max(-32000, min(32000, int(temp_deci_c)))
    mv_clamped = max(0, min(65535, int(bus_mv)))
    alt_clamped = max(-2147483648, min(2147483647, int(altitude_m)))

    payload = struct.pack(">IhHi", ts_clamped, temp_clamped, mv_clamped, alt_clamped)
    data_field_len = len(payload) + 2 - 1

    word0 = apid & 0x07FF
    word1 = (3 << 14) | (seq_count & 0x3FFF)
    body = struct.pack(">HHH", word0, word1, data_field_len) + payload
    crc = compute_crc16(body)
    return body + struct.pack(">H", crc)


def stream_records_udp(records, host: str, port: int, hz: float = 20.0,
                       stride: int = 5, apid: int = 0x301) -> int:
    """Stream downsampled flight telemetry records to sat-telemetry-link over UDP."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    interval = 1.0 / max(hz, 0.5)
    sent = 0
    seq = 0

    try:
        for idx in range(0, len(records), max(1, stride)):
            rec = records[idx]
            ts_ms = int(round(rec["time_s"] * 1000.0))
            # Proxy thermal sensor: 22 C nominal + scaled convective heating load
            temp_c = min(250.0, 22.0 + 0.08 * rec.get("heat_flux_kw_m2", 0.0))
            temp_deci_c = int(round(temp_c * 10.0))
            bus_mv = 28100 - int(rec["g_load"] * 15.0)
            alt_m = int(round(rec["altitude_m"]))

            frame = encode_ccsds_sensor_frame(apid, seq, ts_ms, temp_deci_c, bus_mv, alt_m)
            sock.sendto(frame, (host, port))
            seq = (seq + 1) & 0x3FFF
            sent += 1
            time.sleep(interval)
    finally:
        sock.close()

    return sent
