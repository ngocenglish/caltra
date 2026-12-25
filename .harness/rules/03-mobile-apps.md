# Mobile App Development Rules (Android, Expo, React Native, Flutter)
> Distilled from top-starred repos: `android/skills`, `expo/skills`, `flutter/skills`, `callstackincubator/agent-skills`, `vercel-labs/agent-skills`.

1. **Mobile Performance & Memory**:
   - Use virtualized lists (`FlatList`/`FlashList`, `LazyColumn`, `ListView.builder`) with stable keys; never render unbounded lists inside scroll views.
   - Keep animations on the UI/native thread (Reanimated, Compose animation APIs, Flutter `AnimationController`/implicit animations) and avoid expensive work during frame builds.
   - Downsample large images/bitmaps and prevent memory leaks by disposing controllers, streams, and subscriptions.
2. **Platform Conventions & Safe Areas**:
   - Respect edge-to-edge system bars, notches, keyboard avoidance, and minimum 44–48dp touch targets.
   - Support dark mode, dynamic font scaling, and screen readers (ContentDescription / accessibilityLabel / Semantics).
3. **Android / Jetpack Compose**:
   - Follow unidirectional data flow (StateFlow/UiState + ViewModel), explicit permission checks before sensitive APIs, safe intent handling, and proper Navigation backstack management.
4. **Expo / React Native**:
   - Prefer managed Expo SDK APIs and config plugins; isolate platform-specific code (`*.ios.tsx` / `*.android.tsx` or `Platform.select`).
   - Test with proper TypeScript types and ensure clean Metro/Hermes bundle builds.
5. **Flutter**:
   - Use `const` widgets aggressively, keep `build()` pure without side effects, separate business logic into state controllers/notifiers, and keep widget trees shallow and modular.
