using System;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;

public class HeadTrackingReceiver : MonoBehaviour
{
    [Header("Ustawienia sieciowe UDP")]
    [Tooltip("Port musi zgadzać się z portem w Pythonie (domyślnie 5052)")]
    public int listenPort = 5052;

    [Header("Dane na żywo (tylko do podglądu w Inspektorze)")]
    [Tooltip("Pozycja oczu użytkownika w metrach względem środka ekranu")]
    public Vector3 eyePosition = new Vector3(0f, 0f, -0.65f);

    [Tooltip("Czy kamera w Pythonie aktualnie widzi użytkownika")]
    public bool isTracked = false;

    [Header("Opcjonalne: bezpośrednie podpięcie obiektu")]
    [Tooltip("Jeśli zaznaczone, skrypt sam przesunie obiekt, do którego jest przypięty")]
    public bool applyPositionDirectly = true;

    // Struktura odpowiadająca pakietowi JSON z Pythona:
    // {"x": 0.0152, "y": -0.0210, "z": 0.6012, "tracked": true}
    [Serializable]
    private class TrackingPayload
    {
        public float x;
        public float y;
        public float z;
        public bool tracked;
    }

    private UdpClient _udpClient;
    private Thread _receiveThread;
    private volatile bool _isRunning = false;

    // Zmienne współdzielone między wątkiem sieciowym a głównym wątkiem Unity
    private readonly object _lock = new object();
    private Vector3 _latestPosition = new Vector3(0f, 0f, -0.65f);
    private bool _latestTracked = false;

    private void Start()
    {
        StartReceiver();
    }

    private void StartReceiver()
    {
        try
        {
            _udpClient = new UdpClient(listenPort);
            _isRunning = true;

            _receiveThread = new Thread(ReceiveLoop);
            _receiveThread.IsBackground = true;
            _receiveThread.Start();

            Debug.Log($"[HeadTrackingReceiver] Nasłuchiwanie UDP na porcie {listenPort}...");
        }
        catch (Exception e)
        {
            Debug.LogError($"[HeadTrackingReceiver] Błąd uruchamiania UDP na porcie {listenPort}: {e.Message}");
        }
    }

    private void ReceiveLoop()
    {
        IPEndPoint remoteEndPoint = new IPEndPoint(IPAddress.Any, listenPort);

        while (_isRunning)
        {
            try
            {
                byte[] bytes = _udpClient.Receive(ref remoteEndPoint);
                string json = Encoding.UTF8.GetString(bytes);

                TrackingPayload payload = JsonUtility.FromJson<TrackingPayload>(json);
                if (payload != null)
                {
                    lock (_lock)
                    {
                        // W Unity oś Z skierowana jest w głąb wirtualnego pokoju,
                        // więc obserwator stojący przed monitorem ma ujemne Z (-payload.z).
                        _latestPosition = new Vector3(payload.x, payload.y, -payload.z);
                        _latestTracked = payload.tracked;
                    }
                }
            }
            catch (SocketException)
            {
                // Ignorujemy wyjątek przy zamykaniu gniazda podczas wyłączania sceny
                if (!_isRunning) break;
            }
            catch (Exception e)
            {
                Debug.LogWarning($"[HeadTrackingReceiver] Błąd parsowania pakietu: {e.Message}");
            }
        }
    }

    private void Update()
    {
        // Bezpieczne pobranie najnowszych współrzędnych w głównym wątku Unity
        lock (_lock)
        {
            eyePosition = _latestPosition;
            isTracked = _latestTracked;
        }

        if (applyPositionDirectly)
        {
            transform.localPosition = eyePosition;
        }
    }

    private void OnApplicationQuit()
    {
        StopReceiver();
    }

    private void OnDestroy()
    {
        StopReceiver();
    }

    private void StopReceiver()
    {
        _isRunning = false;

        if (_udpClient != null)
        {
            _udpClient.Close();
            _udpClient = null;
        }

        if (_receiveThread != null && _receiveThread.IsAlive)
        {
            _receiveThread.Join(200);
            _receiveThread = null;
        }
    }
}
