"""
Flight Software (FSW) Telemetry Node.
Implements Pub/Sub UDP Multicasting, decoupling the aggressive physics 
engine loop from the 3D GUI visualization logic.
"""

import socket
import json
from typing import Optional

class TelemetryStream:
    """
    UDP broadcasting system. Acts identically to MAVLink pipelines.
    Physics runs in main process, visualizer runs in a completely separate CLI/Process.
    """
    def __init__(self, port: int = 5005, is_publisher: bool = True):
        self.port = port
        self.is_publisher = is_publisher
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if not is_publisher:
            # Bind to port logic for the subscriber (viz)
            self.sock.bind(('127.0.0.1', port))
            self.sock.setblocking(False)
            
    def publish(self, packet: dict):
        if self.is_publisher:
            # Payload serialization
            payload = json.dumps(packet).encode('utf-8')
            # Broadcast to localhost over UDP
            self.sock.sendto(payload, ('127.0.0.1', self.port))
            
    def poll(self) -> Optional[dict]:
        """
        Drains the UDP buffer and returns the absolute latest telemetry struct.
        """
        latest_packet = None
        if not self.is_publisher:
            while True:
                try:
                    data, _ = self.sock.recvfrom(65535)
                    latest_packet = json.loads(data.decode('utf-8'))
                except BlockingIOError:
                    break
                except Exception:
                    break
        return latest_packet
