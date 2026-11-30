using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Asymetryczna projekcja perspektywiczna (off-axis) wg R. Kooimy,
/// "Generalized Perspective Projection".
/// Kamera stoi w pozycji głowy widza, a jej frustum zawsze przechodzi
/// dokładnie przez krawędzie prostokąta ekranu (ScreenRect).
///
/// headPosition: pozycja głowy w METRACH względem ŚRODKA ekranu:
///   x -> w prawo, y -> w górę, z -> UJEMNE = przed ekranem (po stronie widza).
///
/// Źródło pozycji głowy:
///   1) HeadTrackingReceiver (UDP z MediaPipe), gdy isTracked == true,
///   2) w przeciwnym razie symulacja myszką (jeśli włączona),
///   3) gdy nic nie steruje - płynny powrót do pozycji domyślnej.
/// </summary>
[RequireComponent(typeof(Camera))]
public class OffAxisCamera : MonoBehaviour
{
    [Header("Ekran")]
    [Tooltip("Quad o wymiarach fizycznego ekranu (Scale X/Y = szerokość/wysokość w metrach).")]
    public Transform screen;

    [Header("Pozycja głowy (m, względem środka ekranu)")]
    public Vector3 headPosition = new Vector3(0f, 0f, -0.6f);

    [Header("Head tracking (UDP)")]
    [Tooltip("Obiekt HeadTracker ze skryptem HeadTrackingReceiver. W nim ODZNACZ 'Apply Position Directly'.")]
    public HeadTrackingReceiver receiver;
    [Tooltip("Przesunięcie dodawane do pozycji z trackera. Gdy w Pythonie wciśnięto [C] (kalibracja), zostaw 0. " +
             "Bez kalibracji punktem zero jest kamerka nad ekranem - wtedy wpisz jej położenie względem środka ekranu, np. (0, 0.12, 0).")]
    public Vector3 trackerOffset = Vector3.zero;
    [Tooltip("Czas wygładzania ruchu w bok i w pionie (s). Mniej = szybsza reakcja.")]
    [Range(0f, 0.5f)] public float smoothTimeXY = 0.05f;
    [Tooltip("Czas wygładzania odległości od ekranu (s). Z z kamerki jest najbardziej zaszumione, więc wygładzamy je mocniej.")]
    [Range(0f, 1f)] public float smoothTimeZ = 0.25f;
    [Tooltip("Martwa strefa dla odległości (m): zmiany Z mniejsze niż ta wartość są ignorowane (usuwa 'pulsowanie').")]
    [Range(0f, 0.05f)] public float deadzoneZ = 0.015f;
    [Tooltip("Martwa strefa dla ruchu w bok i w pionie (m).")]
    [Range(0f, 0.02f)] public float deadzoneXY = 0.002f;

    [Header("Symulacja myszką (gdy tracker nie widzi twarzy)")]
    public bool useMouseSimulation = true;
    [Tooltip("Maksymalne wychylenie głowy w bok i w pionie przy myszce na krawędzi okna.")]
    public float mouseRange = 0.3f;
    [Tooltip("Zmiana odległości od ekranu na jeden 'ząbek' kółka myszy.")]
    public float scrollStep = 0.03f;
    public float minDistance = 0.2f;
    public float maxDistance = 1.5f;
    [Tooltip("Szybkość powrotu do pozycji domyślnej, gdy nikt nie steruje.")]
    public float returnSpeed = 2f;

    [Header("Przycinanie")]
    [Tooltip("Ustawia bliską płaszczyznę przycinania dokładnie na ekranie, żeby nic przed 'szybą' nie było rysowane.")]
    public bool nearPlaneAtScreen = true;
    public float nearClip = 0.01f;
    public float farClip = 50f;

    Camera cam;
    Vector3 defaultHead;
    Vector3 trackedTarget;
    Vector3 velocity;
    bool hasTarget;

    // Przesuwa 'current' w stronę 'raw' tylko o tyle, o ile raw wychodzi poza martwą strefę
    static float ApplyDeadzone(float current, float raw, float zone)
    {
        float diff = raw - current;
        if (Mathf.Abs(diff) <= zone) return current;
        return raw - Mathf.Sign(diff) * zone;
    }

    void Awake()
    {
        cam = GetComponent<Camera>();
        defaultHead = headPosition;
    }

    void LateUpdate()
    {
        if (screen == null) return;

        UpdateHeadPosition();

        // Osie ekranu w świecie. Quad patrzy przodem (+Z) w głąb pokoju.
        Vector3 center = screen.position;
        Vector3 vr = screen.right;          // w prawo
        Vector3 vu = screen.up;             // w górę
        Vector3 vn = -screen.forward;       // normalna ekranu skierowana DO widza

        float halfW = screen.lossyScale.x * 0.5f;
        float halfH = screen.lossyScale.y * 0.5f;

        // Narożniki ekranu: lewy dolny, prawy dolny, lewy górny
        Vector3 pa = center - vr * halfW - vu * halfH;
        Vector3 pb = center + vr * halfW - vu * halfH;
        Vector3 pc = center - vr * halfW + vu * halfH;

        // Pozycja oka w świecie
        Vector3 pe = center + vr * headPosition.x + vu * headPosition.y + screen.forward * headPosition.z;

        // Wektory od oka do narożników
        Vector3 va = pa - pe;
        Vector3 vb = pb - pe;
        Vector3 vc = pc - pe;

        // Odległość oka od płaszczyzny ekranu
        float d = -Vector3.Dot(va, vn);
        if (d < 0.01f) return; // głowa za ekranem - ignorujemy

        float n = nearPlaneAtScreen ? d : nearClip;
        float f = Mathf.Max(farClip, n + 0.1f);

        // Granice frustum na bliskiej płaszczyźnie
        float l = Vector3.Dot(vr, va) * n / d;
        float r = Vector3.Dot(vr, vb) * n / d;
        float b = Vector3.Dot(vu, va) * n / d;
        float t = Vector3.Dot(vu, vc) * n / d;

        // Kamera w oku, zawsze równoległa do ekranu
        transform.SetPositionAndRotation(pe, Quaternion.LookRotation(screen.forward, vu));

        cam.nearClipPlane = n;
        cam.farClipPlane = f;
        cam.projectionMatrix = Matrix4x4.Frustum(l, r, b, t, n, f);
    }

    void UpdateHeadPosition()
    {
        // 1) Tracker widzi twarz -> bierzemy pozycję z UDP
        if (receiver != null && receiver.isTracked)
        {
            Vector3 raw = receiver.eyePosition + trackerOffset;

            // Martwa strefa: cel przesuwa się dopiero, gdy surowa pozycja wyjdzie poza próg
            if (!hasTarget) { trackedTarget = raw; hasTarget = true; }
            trackedTarget.x = ApplyDeadzone(trackedTarget.x, raw.x, deadzoneXY);
            trackedTarget.y = ApplyDeadzone(trackedTarget.y, raw.y, deadzoneXY);
            trackedTarget.z = ApplyDeadzone(trackedTarget.z, raw.z, deadzoneZ);

            // Wygładzanie niezależne od liczby klatek, osobno dla XY i Z
            float dt = Time.unscaledDeltaTime;
            headPosition.x = Mathf.SmoothDamp(headPosition.x, trackedTarget.x, ref velocity.x, smoothTimeXY, Mathf.Infinity, dt);
            headPosition.y = Mathf.SmoothDamp(headPosition.y, trackedTarget.y, ref velocity.y, smoothTimeXY, Mathf.Infinity, dt);
            headPosition.z = Mathf.SmoothDamp(headPosition.z, trackedTarget.z, ref velocity.z, smoothTimeZ, Mathf.Infinity, dt);
            return;
        }

        hasTarget = false;
        velocity = Vector3.zero;

        // 2) Brak trackingu -> myszka (do testów)
        if (useMouseSimulation && Mouse.current != null)
        {
            SimulateHeadWithMouse();
            return;
        }

        // 3) Nikt nie steruje -> płynny powrót do środka (zamiast skoku)
        headPosition = Vector3.Lerp(headPosition, defaultHead, Time.deltaTime * returnSpeed);
    }

    void SimulateHeadWithMouse()
    {
        var mouse = Mouse.current;

        Vector2 p = mouse.position.ReadValue();
        float nx = Mathf.Clamp01(p.x / Screen.width) * 2f - 1f;   // -1..1
        float ny = Mathf.Clamp01(p.y / Screen.height) * 2f - 1f;  // -1..1

        headPosition.x = nx * mouseRange;
        headPosition.y = ny * mouseRange;

        float scroll = mouse.scroll.ReadValue().y;
        if (Mathf.Abs(scroll) > 0.01f)
        {
            float dist = -headPosition.z - Mathf.Sign(scroll) * scrollStep;
            headPosition.z = -Mathf.Clamp(dist, minDistance, maxDistance);
        }

        var kb = Keyboard.current;
        if (kb != null && kb.rKey.wasPressedThisFrame)
            headPosition = defaultHead;
    }

    void OnDisable()
    {
        if (cam != null) cam.ResetProjectionMatrix();
    }

    // Podgląd w widoku sceny: prostokąt ekranu, oko i promienie do narożników
    void OnDrawGizmos()
    {
        if (screen == null) return;
        Vector3 c = screen.position;
        Vector3 vr = screen.right * screen.lossyScale.x * 0.5f;
        Vector3 vu = screen.up * screen.lossyScale.y * 0.5f;
        Vector3[] k = { c - vr - vu, c + vr - vu, c + vr + vu, c - vr + vu };
        Vector3 pe = c + screen.right * headPosition.x + screen.up * headPosition.y + screen.forward * headPosition.z;

        Gizmos.color = Color.cyan;
        for (int i = 0; i < 4; i++) Gizmos.DrawLine(k[i], k[(i + 1) % 4]);
        Gizmos.color = Color.yellow;
        Gizmos.DrawSphere(pe, 0.02f);
        foreach (var corner in k) Gizmos.DrawLine(pe, corner);
    }
}
