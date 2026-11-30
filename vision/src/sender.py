import json
import socket


class UDPSender:
    """
    Bezblokujący nadajnik UDP przesyłający pozycję głowy (X, Y, Z)
    w formacie JSON do silnika Unity.
    """
    def __init__(self, host="127.0.0.1", port=5052):
        self.host = host
        self.port = port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, coords, default_z=0.65):
        """
        Wysyła współrzędne (x, y, z) w metrach.
        Jeśli coords is None (brak detekcji), wysyła tracked=False oraz pozycję spoczynkową.
        """
        if coords is not None:
            payload = {
                "x": round(float(coords[0]), 4),
                "y": round(float(coords[1]), 4),
                "z": round(float(coords[2]), 4),
                "tracked": True
            }
        else:
            payload = {
                "x": 0.0,
                "y": 0.0,
                "z": round(float(default_z), 4),
                "tracked": False
            }

        message = json.dumps(payload).encode("utf-8")
        try:
            self.sock.sendto(message, (self.host, self.port))
        except OSError as e:
            print(f"[UDP Error] Nie udało się wysłać pakietu: {e}")

    def close(self):
        self.sock.close()