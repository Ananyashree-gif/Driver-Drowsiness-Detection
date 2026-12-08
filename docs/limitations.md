# Limitations and honest status

* Academic prototype - NOT a certified safety system. It never controls the vehicle, never claims to prevent
  accidents, never sends real SMS/calls and never reads GPS.
* No dataset ships with the project; NITYMED, MRL, YawDD and UTA-RLDD must be downloaded and prepared.
  No CNN weights are included. **Any accuracy figure must come from your own training/evaluation run.**
* The CNN follows the DD-AI layout but is not the exact original (kernel size, padding, dropout placement,
  optimiser assumed). The MAR "55" threshold scale in Florez et al. is unclear; 0.55 is an assumption.
* EAR depends on lighting, glasses, camera angle and face shape; calibrate per driver.
* Head pose uses a generic 3-D face model and approximate camera intrinsics: angles are approximate.
* Google speech recognition needs internet; noisy cabins reduce accuracy. Manual acknowledgement is the fallback.
* Webcam only: radar (Siddiqui) and GSR (Bajaj) methods are not implemented.
* Tested only with automated unit tests using mocks/synthetic data. Real webcam, microphone, speaker,
  Tkinter dashboard and ESP32 behaviour must be verified by the team on the target Windows machine.
