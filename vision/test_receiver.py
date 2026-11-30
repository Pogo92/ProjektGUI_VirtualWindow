import socket

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("127.0.0.1", 5052))
print("Nasłuchuję pakietów UDP na porcie 5052...")

while True:
    data, _ = sock.recvfrom(1024)
    print("Odebrano:", data.decode("utf-8"))