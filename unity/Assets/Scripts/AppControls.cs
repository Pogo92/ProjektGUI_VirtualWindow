using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// Sterowanie aplikacją w buildzie:
///   Esc  - wyjście z programu
///   F11  - przełączenie pełny ekran / okno
/// W edytorze Esc zatrzymuje tryb Play.
/// Dodaj ten skrypt do dowolnego obiektu w scenie (np. pustego "AppControls").
/// </summary>
public class AppControls : MonoBehaviour
{
    void Update()
    {
        var kb = Keyboard.current;
        if (kb == null) return;

        if (kb.escapeKey.wasPressedThisFrame)
        {
#if UNITY_EDITOR
            UnityEditor.EditorApplication.isPlaying = false;
#else
            Application.Quit();
#endif
        }

        if (kb.f11Key.wasPressedThisFrame)
        {
            Screen.fullScreenMode = Screen.fullScreenMode == FullScreenMode.Windowed
                ? FullScreenMode.FullScreenWindow
                : FullScreenMode.Windowed;
        }
    }
}
