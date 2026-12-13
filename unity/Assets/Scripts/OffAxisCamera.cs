using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Asymetryczna projekcja perspektywiczna (off-axis) wg R. Kooimy,
/// "Generalized Perspective Projection" (2009).
///
/// Macierze są budowane JAWNIE, element po elemencie:
///   P  - macierz projekcji (frustum o stałej bliskiej płaszczyźnie n),
///   V  = Mᵀ · T(-pe) - macierz widoku: obrót do układu ekranu i przesunięcie o pozycję oka.
/// Nie używamy pola widzenia (FOV) kamery ani nie skalujemy sceny:
/// cały efekt wynika z położenia oka względem fizycznego prostokąta ekranu.
///
/// Stała bliska płaszczyzna (domyślnie 2 cm od oka) pozwala widzieć obiekty
/// znajdujące się PRZED płaszczyzną ekranu (między widzem a monitorem).
///
/// headPosition: pozycja oczu w METRACH względem ŚRODKA ekranu:
///   x -> w prawo, y -> w górę, z -> UJEMNE = przed ekranem (po stronie widza).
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
    [Tooltip("Przesunięcie dodawane do pozycji z trackera (0, gdy w Pythonie wykonano kalibrację [C]).")]
    public Vector3 trackerOffset = Vector3.zero;
    [Tooltip("Opóźnienie odtwarzania (s). Pozycja jest interpolowana liniowo między dwiema ostatnimi próbkami z trackera, " +
             "co usuwa skoki przy nierównym FPS kamerki. Ok. 1-1,5 odstępu między próbkami (np. 0.04 przy 25-40 FPS).")]
    [Range(0f, 0.15f)] public float interpolationDelay = 0.04f;
    [Tooltip("Gdy nowe próbki przestają przychodzić (np. tracker na chwilę zgubił twarz przy szybkim ruchu), " +
             "pozycja jest przewidywana z ostatniej prędkości głowy, najwyżej przez tyle sekund. 0 = wyłączone.")]
    [Range(0f, 0.2f)] public float maxExtrapolation = 0.08f;
    [Tooltip("Czas wygładzania ruchu w bok i w pionie (s).")]
    [Range(0f, 0.5f)] public float smoothTimeXY = 0.03f;
    [Tooltip("Czas wygładzania odległości od ekranu (s).")]
    [Range(0f, 1f)] public float smoothTimeZ = 0.25f;
    [Tooltip("Martwa strefa dla odległości (m).")]
    [Range(0f, 0.05f)] public float deadzoneZ = 0.015f;
    [Tooltip("Martwa strefa dla ruchu w bok i w pionie (m).")]
    [Range(0f, 0.02f)] public float deadzoneXY = 0f;

    [Header("Symulacja myszką (gdy tracker nie widzi twarzy)")]
    public bool useMouseSimulation = false;
    public float mouseRange = 0.3f;
    public float scrollStep = 0.03f;
    public float minDistance = 0.2f;
    public float maxDistance = 1.5f;
    [Tooltip("Szybkość powrotu do pozycji domyślnej, gdy nikt nie steruje.")]
    public float returnSpeed = 2f;

    [Header("Płaszczyzny przycinania (stałe)")]
    [Tooltip("Odległość bliskiej płaszczyzny od oka (m). Musi być mniejsza niż odległość oka od najbliższego obiektu przed ekranem.")]
    public float nearClip = 0.02f;
    public float farClip = 50f;

    [Header("Podgląd (tylko do odczytu)")]
    [SerializeField] Matrix4x4 projection;
    [SerializeField] Matrix4x4 view;

    Camera cam;
    Vector3 defaultHead;
    Vector3 trackedTarget;
    Vector3 velocity;
    bool hasTarget;

    // Bufor ostatnich próbek z trackera: (czas nadejścia, pozycja)
    readonly System.Collections.Generic.List<(float t, Vector3 p)> samples =
        new System.Collections.Generic.List<(float t, Vector3 p)>();
    Vector3 lastRaw;

    void Awake()
    {
        cam = GetComponent<Camera>();
        defaultHead = headPosition;
        cam.nearClipPlane = nearClip;
        cam.farClipPlane = farClip;
    }

    void LateUpdate()
    {
        if (screen == null) return;

        UpdateHeadPosition();

        // --- Układ ekranu (Kooima: vr, vu, vn) -----------------------------
        Vector3 center = screen.position;
        Vector3 vr = screen.right;      // oś "w prawo" ekranu
        Vector3 vu = screen.up;         // oś "w górę" ekranu
        Vector3 vn = -screen.forward;   // normalna ekranu, skierowana DO widza

        float halfW = screen.lossyScale.x * 0.5f;
        float halfH = screen.lossyScale.y * 0.5f;

        // Narożniki ekranu: pa - lewy dolny, pb - prawy dolny, pc - lewy górny
        Vector3 pa = center - vr * halfW - vu * halfH;
        Vector3 pb = center + vr * halfW - vu * halfH;
        Vector3 pc = center - vr * halfW + vu * halfH;

        // Pozycja oka w świecie
        Vector3 pe = center + vr * headPosition.x + vu * headPosition.y - vn * headPosition.z;

        // Wektory od oka do narożników
        Vector3 va = pa - pe;
        Vector3 vb = pb - pe;
        Vector3 vc = pc - pe;

        // Odległość oka od płaszczyzny ekranu
        float d = -Vector3.Dot(va, vn);
        if (d < 0.01f) return; // oko za płaszczyzną ekranu - pomijamy klatkę

        float n = nearClip;
        float f = farClip;

        // Granice frustum na bliskiej płaszczyźnie (skalowane n/d)
        float l = Vector3.Dot(vr, va) * n / d;
        float r = Vector3.Dot(vr, vb) * n / d;
        float b = Vector3.Dot(vu, va) * n / d;
        float t = Vector3.Dot(vu, vc) * n / d;

        // --- P: macierz projekcji (konwencja OpenGL, której oczekuje Unity) --
        projection = Matrix4x4.zero;
        projection[0, 0] = 2f * n / (r - l);
        projection[0, 2] = (r + l) / (r - l);
        projection[1, 1] = 2f * n / (t - b);
        projection[1, 2] = (t + b) / (t - b);
        projection[2, 2] = -(f + n) / (f - n);
        projection[2, 3] = -2f * f * n / (f - n);
        projection[3, 2] = -1f;

        // --- V = Mᵀ · T(-pe): macierz widoku --------------------------------
        // Wiersze Mᵀ to osie ekranu, ostatnia kolumna to przesunięcie o -pe.
        view = Matrix4x4.identity;
        view.SetRow(0, new Vector4(vr.x, vr.y, vr.z, -Vector3.Dot(vr, pe)));
        view.SetRow(1, new Vector4(vu.x, vu.y, vu.z, -Vector3.Dot(vu, pe)));
        view.SetRow(2, new Vector4(vn.x, vn.y, vn.z, -Vector3.Dot(vn, pe)));
        view.SetRow(3, new Vector4(0f, 0f, 0f, 1f));

        cam.projectionMatrix = projection;
        cam.worldToCameraMatrix = view;

        // Transform kamery utrzymujemy zgodny z macierzą widoku, bo z niego
        // korzystają systemy silnika (cienie, mgła, LOD, sondy odbić).
        transform.SetPositionAndRotation(pe, Quaternion.LookRotation(-vn, vu));
    }

    void UpdateHeadPosition()
    {
        // 1) Tracker widzi twarz -> pozycja z UDP
        if (receiver != null && receiver.isTracked)
        {
            float now = Time.unscaledTime;
            Vector3 incoming = receiver.eyePosition + trackerOffset;

            // Nowa próbka z UDP (wartość się zmieniła) -> zapis do bufora z czasem nadejścia
            if (samples.Count == 0 || incoming != lastRaw)
            {
                samples.Add((now, incoming));
                lastRaw = incoming;
                while (samples.Count > 2 && samples[1].t < now - 0.5f) samples.RemoveAt(0);
            }

            // Odtwarzanie z opóźnieniem: interpolacja liniowa między próbkami w chwili (now - delay)
            Vector3 raw = SampleAt(now - interpolationDelay);

            if (!hasTarget) { trackedTarget = raw; hasTarget = true; }
            trackedTarget.x = ApplyDeadzone(trackedTarget.x, raw.x, deadzoneXY);
            trackedTarget.y = ApplyDeadzone(trackedTarget.y, raw.y, deadzoneXY);
            trackedTarget.z = ApplyDeadzone(trackedTarget.z, raw.z, deadzoneZ);

            float dt = Time.unscaledDeltaTime;
            headPosition.x = Mathf.SmoothDamp(headPosition.x, trackedTarget.x, ref velocity.x, smoothTimeXY, Mathf.Infinity, dt);
            headPosition.y = Mathf.SmoothDamp(headPosition.y, trackedTarget.y, ref velocity.y, smoothTimeXY, Mathf.Infinity, dt);
            headPosition.z = Mathf.SmoothDamp(headPosition.z, trackedTarget.z, ref velocity.z, smoothTimeZ, Mathf.Infinity, dt);
            return;
        }

        hasTarget = false;
        velocity = Vector3.zero;
        samples.Clear();

        // 2) Symulacja myszką (opcjonalna, do testów)
        if (useMouseSimulation && Mouse.current != null)
        {
            SimulateHeadWithMouse();
            return;
        }

        // 3) Nikt nie steruje -> płynny powrót do pozycji domyślnej
        headPosition = Vector3.Lerp(headPosition, defaultHead, Time.deltaTime * returnSpeed);
    }

    // Pozycja z bufora w chwili t: interpolacja liniowa między próbkami,
    // a za ostatnią próbką krótka ekstrapolacja z ostatniej prędkości (ograniczona maxExtrapolation).
    Vector3 SampleAt(float t)
    {
        int n = samples.Count;
        if (n == 1) return samples[0].p;
        if (t >= samples[n - 1].t)
        {
            var last = samples[n - 1];
            var prev = samples[n - 2];
            float span = last.t - prev.t;
            if (maxExtrapolation <= 0f || span < 1e-4f || span > 0.25f) return last.p;
            Vector3 v = (last.p - prev.p) / span;
            return last.p + v * Mathf.Min(t - last.t, maxExtrapolation);
        }
        if (t <= samples[0].t) return samples[0].p;
        for (int i = n - 2; i >= 0; i--)
        {
            if (samples[i].t <= t)
            {
                var a = samples[i];
                var b = samples[i + 1];
                float k = (t - a.t) / Mathf.Max(b.t - a.t, 1e-4f);
                return Vector3.Lerp(a.p, b.p, k);
            }
        }
        return samples[0].p;
    }

    static float ApplyDeadzone(float current, float raw, float zone)
    {
        float diff = raw - current;
        if (Mathf.Abs(diff) <= zone) return current;
        return raw - Mathf.Sign(diff) * zone;
    }

    void SimulateHeadWithMouse()
    {
        var mouse = Mouse.current;

        Vector2 p = mouse.position.ReadValue();
        float nx = Mathf.Clamp01(p.x / Screen.width) * 2f - 1f;
        float ny = Mathf.Clamp01(p.y / Screen.height) * 2f - 1f;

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
        if (cam != null)
        {
            cam.ResetProjectionMatrix();
            cam.ResetWorldToCameraMatrix();
        }
    }

    // Podgląd w widoku Scene: prostokąt ekranu, oko i promienie do narożników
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
