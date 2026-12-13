package com.valeria.app.triage

/**
 * Deterministic safety net that runs on the user's own words, next to the model.
 *
 * The fine-tuned model gets the exact red-flag set right only about 84% of the time, so any red flag
 * found here is added to the model's flags (never removed). It errs toward over-triage on purpose:
 * "no bone sticking out" still matches "bone sticking out". Keywords match whole words only.
 *
 * Some flags in the label set need judgement the rules can't make safely (for example a burn on the hands
 * counts as sensitive_area_burn, but flagging every hand burn would send everyone to 911), so those are
 * left to the model.
 */
object RedFlagRules {

    private val flagKeywords: Map<String, List<String>> = mapOf(
        "breathing" to listOf(
            "can't breathe", "cant breathe", "cannot breathe", "can not breathe", "not breathing",
            "stopped breathing", "trouble breathing", "difficulty breathing", "hard to breathe",
            "struggling to breathe", "short of breath", "choking", "choked", "turning blue"
        ),
        "unconscious" to listOf(
            "unconscious", "passed out", "fainted", "not responding", "unresponsive", "won't wake up",
            "wont wake up", "knocked out", "blacked out"
        ),
        "severe_bleeding" to listOf(
            "won't stop bleeding", "wont stop bleeding", "can't stop the bleeding", "cant stop the bleeding",
            "can't stop bleeding", "cant stop bleeding", "bleeding a lot", "bleeding heavily", "heavy bleeding",
            "spurting", "gushing", "pouring blood", "soaked through", "blood everywhere", "lots of blood"
        ),
        "deep_wound" to listOf(
            "deep cut", "very deep", "gaping", "see the fat", "see fat", "see muscle", "see the muscle",
            "stab", "stabbed", "stab wound", "puncture wound", "gunshot", "got shot", "been shot"
        ),
        "embedded_object" to listOf(
            "impaled", "embedded", "stuck in the wound", "still in the wound", "sticking out of my",
            "sticking out of his", "sticking out of her", "sticking out of their", "glass stuck", "nail went through"
        ),
        "bone_exposed" to listOf(
            "bone sticking out", "bone is sticking out", "bone poking out", "bone is poking out", "see the bone",
            "see bone", "bone through the skin", "bone showing", "bone is showing"
        ),
        "deformity" to listOf(
            "bent", "bent wrong", "looks bent", "deformed", "wrong angle", "weird angle", "odd angle",
            "wrong way", "crooked", "out of place", "dislocated", "misshapen"
        ),
        "numb_or_cold_limb" to listOf(
            "numb", "can't feel my", "cant feel my", "can't feel his", "can't feel her", "no feeling",
            "cold and blue", "turned blue", "gone blue", "pale and cold", "ice cold"
        ),
        "chemical_or_electrical_burn" to listOf(
            "chemical", "chemicals", "acid", "bleach", "lye", "drain cleaner", "oven cleaner", "electrical burn",
            "electrocuted", "electric shock", "shocked by", "live wire", "power line"
        ),
        "head_injury" to listOf(
            "concussion", "knocked out"
        ),
        "chest_pain" to listOf(
            "chest pain", "chest hurts", "pain in my chest", "pressure in my chest", "chest pressure",
            "chest tightness", "tight chest"
        ),
        "seizure" to listOf(
            "seizure", "seizures", "having a seizure", "seizing", "convulsing", "convulsions"
        ),
        "eye_injury" to listOf(
            "in my eye", "in his eye", "in her eye", "in their eye", "in the eye", "my eye is", "eye is bleeding",
            "poked my eye", "scratched my eye", "eye injury", "hurt my eye", "eyeball"
        )
    )

    private val headHit = listOf(
        "hit my head", "hit his head", "hit her head", "hit their head", "bumped my head", "banged my head",
        "head injury", "hurt my head", "fell on my head", "hit the head", "hit in the head", "head hit"
    )
    private val headSymptoms = listOf(
        "confused", "confusion", "vomit", "vomiting", "threw up", "throwing up", "dizzy", "drowsy", "sleepy",
        "can't remember", "cant remember", "doesn't remember", "memory", "blurry", "slurred", "passed out"
    )

    private val burnWords = listOf("burn", "burns", "burned", "burnt", "scald", "scalded", "scalding")
    private val sensitiveBurnAreas = listOf(
        "face", "eye", "eyes", "mouth", "lips", "lip", "throat", "genitals", "groin", "private parts"
    )
    private val largeBurnWords = listOf(
        "whole arm", "whole leg", "whole hand", "whole back", "whole chest", "all over", "large area",
        "big area", "huge burn", "big blisters", "lots of blisters", "covered in blisters"
    )

    /** "I bent down to pick it up" describes the person moving, not a deformed limb. */
    private val bendingPhrases = listOf(
        "bent down", "bent over", "bent forward", "bent to", "i bent", "he bent", "she bent", "they bent", "we bent"
    )

    private fun stripBendingDown(input: String): String =
        bendingPhrases.fold(input) { acc, p ->
            acc.replace(regexCache.getOrPut(p) { Regex("(?<![a-z0-9'])" + Regex.escape(p) + "(?![a-z0-9'])") }, " ")
        }

    private val regexCache = HashMap<String, Regex>()

    /** Red flags found in [text], in the order of the label set. Empty when nothing matched. */
    fun detect(text: String): Set<String> {
        val input = normalize(text)
        if (input.isBlank()) return emptySet()
        val found = linkedSetOf<String>()
        for ((flag, words) in flagKeywords) {
            val scope = if (flag == "deformity") stripBendingDown(input) else input
            if (matches(scope, words)) found.add(flag)
        }
        if (matches(input, headHit) && matches(input, headSymptoms)) found.add("head_injury")
        if (matches(input, burnWords)) {
            if (matches(input, sensitiveBurnAreas)) found.add("sensitive_area_burn")
            if (matches(input, largeBurnWords)) found.add("large_burn")
        }
        return found
    }

    /** Choking is handled before anything else, with its own vetted instructions. */
    fun isChoking(text: String): Boolean = matches(
        normalize(text),
        listOf(
            "choke", "choked", "choking", "something stuck in my throat", "food stuck", "stuck in my throat",
            "stuck in his throat", "stuck in her throat", "stuck in their throat"
        )
    )

    internal fun normalize(input: String): String =
        input.lowercase()
            .replace('’', '\'')
            .replace(Regex("[^a-z0-9' ]"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()

    private fun matches(input: String, keywords: List<String>): Boolean =
        keywords.any { kw ->
            regexCache.getOrPut(kw) { Regex("(?<![a-z0-9'])" + Regex.escape(kw) + "(?![a-z0-9'])") }
                .containsMatchIn(input)
        }
}
