plugins {
    // 8.5.1+ ZIP-aligns uncompressed JNI libs for 16 KB page-size devices (Play requirement Nov 2025)
    id("com.android.application") version "8.13.2" apply false
    // Kotlin 2.x: the LiteRT-LM library is built with Kotlin 2, which Kotlin 1.9 can't read.
    id("org.jetbrains.kotlin.android") version "2.4.21" apply false
    id("org.jetbrains.kotlin.plugin.compose") version "2.4.21" apply false
}
