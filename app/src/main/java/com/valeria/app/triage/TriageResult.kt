package com.valeria.app.triage

import org.json.JSONArray
import org.json.JSONObject

/**
 * What the fine-tuned model returns: a label, never treatment text.
 * {"category": "...", "also": [...], "emergency": bool, "red_flags": [...], "body_part": "..."|null, "clarify": "..."|null}
 */
data class TriageResult(
    val category: String,
    val also: List<String>,
    val emergency: Boolean,
    val redFlags: List<String>,
    val bodyPart: String?,
    val clarify: String?
) {
    companion object {
        val CATEGORIES = setOf(
            "abrasion", "laceration", "burn", "sprain", "bruise", "nosebleed", "fracture", "none", "unclear"
        )
        val RED_FLAGS = setOf(
            "breathing", "unconscious", "severe_bleeding", "deep_wound", "embedded_object", "bone_exposed",
            "deformity", "numb_or_cold_limb", "large_burn", "sensitive_area_burn", "chemical_or_electrical_burn",
            "head_injury", "chest_pain", "seizure", "eye_injury"
        )

        /**
         * Pulls the first JSON object out of the model's reply and validates it.
         * Returns null when there is no usable object or the category is not one of [CATEGORIES],
         * so the caller falls back to the rule-based responder. Unknown red flags and "also" entries are dropped.
         */
        fun parse(raw: String): TriageResult? {
            val start = raw.indexOf('{')
            val end = raw.lastIndexOf('}')
            if (start < 0 || end <= start) return null
            val obj = try {
                JSONObject(raw.substring(start, end + 1))
            } catch (_: Exception) {
                return null
            }
            val category = obj.optString("category", "").trim().lowercase()
            if (category !in CATEGORIES) return null
            val also = strings(obj.optJSONArray("also")).map { it.lowercase() }
                .filter { it in CATEGORIES && it != category && it != "none" && it != "unclear" }
                .distinct()
            val flags = strings(obj.optJSONArray("red_flags")).map { it.lowercase() }
                .filter { it in RED_FLAGS }
                .distinct()
            return TriageResult(
                category = category,
                also = also,
                emergency = obj.optBoolean("emergency", false) || flags.isNotEmpty(),
                redFlags = flags,
                bodyPart = nullableString(obj, "body_part"),
                clarify = nullableString(obj, "clarify")
            )
        }

        private fun strings(arr: JSONArray?): List<String> {
            if (arr == null) return emptyList()
            return (0 until arr.length()).mapNotNull { i -> arr.optString(i, "").trim().takeIf { it.isNotEmpty() } }
        }

        private fun nullableString(obj: JSONObject, key: String): String? {
            if (!obj.has(key) || obj.isNull(key)) return null
            return obj.optString(key, "").trim().takeIf { it.isNotEmpty() && it != "null" }
        }
    }
}
