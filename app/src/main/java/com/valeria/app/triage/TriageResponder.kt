package com.valeria.app.triage

import com.valeria.app.firstaid.FirstAidResponse

/**
 * Turns the model's triage label into what Valeria says. All treatment text comes from the app's own
 * vetted protocol cards ([FirstAidResponse]); the model only picks which cards apply.
 *
 * Order of decisions:
 *   1. Choking words -> choking instructions (rules, before anything else).
 *   2. Red flags = model flags + [RedFlagRules] flags from the user's words. Any flag -> emergency first.
 *   3. Deformity or exposed bone overrides sprain/bruise/unclear/none -> fracture card.
 *   4. "unclear" (and no emergency) -> ask the model's clarify question and wait for the answer.
 *   5. "none" -> the rule-based responder handles greetings, head bumps, general help.
 *   6. Otherwise the card for the category, then cards for "also".
 */
object TriageResponder {

    data class Reply(
        val text: String,
        /** True when Valeria asked a question and the next answer should be read together with this input. */
        val askedClarifyingQuestion: Boolean,
        val emergency: Boolean,
        /** The red flags that were acted on, for the debug line. */
        val redFlags: Set<String>,
        /** Which path produced the reply: "model", "rules" (model missing or unreadable), "choking". */
        val source: String
    )

    private const val DEFAULT_CLARIFY =
        "Can you tell me a bit more? Is it a cut, a scrape, a burn, a twist, a bump, or could something be broken?"

    /**
     * @param userText what the user said or typed (may be blank when only a photo was sent)
     * @param model the parsed model output, or null when the model is missing or its reply was not valid JSON
     * @param hadPhoto whether a photo was part of this turn
     */
    fun respond(userText: String, model: TriageResult?, hadPhoto: Boolean): Reply {
        if (RedFlagRules.isChoking(userText)) {
            return Reply(FirstAidResponse.chokingCard(), false, true, setOf("breathing"), "choking")
        }

        val ruleFlags = RedFlagRules.detect(userText)
        val flags = linkedSetOf<String>().apply {
            model?.redFlags?.let { addAll(it) }
            addAll(ruleFlags)
        }

        if (model == null) return rulesOnly(userText, flags, hadPhoto)

        var category = model.category
        if (("deformity" in flags || "bone_exposed" in flags) &&
            category in setOf("sprain", "bruise", "unclear", "none")
        ) {
            category = "fracture"
        }
        val emergency = model.emergency || flags.isNotEmpty()

        if (category == "unclear" && !emergency) {
            val q = model.clarify?.takeIf { it.isNotBlank() } ?: DEFAULT_CLARIFY
            return Reply(q, true, false, flags, "model")
        }

        val cards = (listOf(category) + model.also)
            .filter { it != "none" && it != "unclear" }
            .distinct()
            .mapNotNull { FirstAidResponse.protocolCard(it) }
            .toMutableList()
        if ("head_injury" in flags) cards.add(0, FirstAidResponse.headInjuryCard())

        val parts = mutableListOf<String>()
        if (emergency) {
            parts += FirstAidResponse.emergencyCard()
            flagAdvice(flags).takeIf { it.isNotEmpty() }?.let { parts += it }
            if (cards.isNotEmpty()) parts += "While you wait for help: " + cards.joinToString(" Next: ")
        } else if (cards.isNotEmpty()) {
            parts += if (cards.size == 1) cards.first()
            else "You mentioned more than one injury. I'll go through them one at a time. " + cards.joinToString(" Next: ")
        } else {
            // category "none" with no red flags: let the rules handle greetings, general help, head bumps.
            parts += if (userText.isNotBlank()) FirstAidResponse.respond(userText)
            else "I couldn't see an injury in that photo. Tell me what happened, or try another photo."
        }
        return Reply(parts.joinToString(" "), false, emergency, flags, "model")
    }

    private fun rulesOnly(userText: String, flags: Set<String>, hadPhoto: Boolean): Reply {
        if (userText.isBlank()) {
            val msg = if (hadPhoto) {
                "I couldn't read that photo. Tell me what happened in a short sentence."
            } else {
                "I didn't hear that. Tell me what happened or describe your injury in a short sentence."
            }
            return Reply(msg, false, false, flags, "rules")
        }
        val base = FirstAidResponse.respond(userText)
        if (flags.isEmpty() || base.startsWith(FirstAidResponse.EMERGENCY_PREFIX)) {
            return Reply(base, false, flags.isNotEmpty(), flags, "rules")
        }
        // The rules responder missed a red flag that RedFlagRules caught: put the emergency first.
        val text = listOf(FirstAidResponse.emergencyCard(), flagAdvice(flags), "While you wait for help: $base")
            .filter { it.isNotBlank() }
            .joinToString(" ")
        return Reply(text, false, true, flags, "rules")
    }

    /** Short, vetted do-and-don't lines for specific red flags. Treatment details stay in the cards. */
    private fun flagAdvice(flags: Set<String>): String {
        val lines = linkedSetOf<String>()
        for (f in flags) {
            when (f) {
                "severe_bleeding", "deep_wound" ->
                    lines += "Press firmly on the wound with a clean cloth and don't let go."
                "embedded_object" ->
                    lines += "Don't pull out anything stuck in the wound. Pad around it and keep it still."
                "bone_exposed" ->
                    lines += "Don't push the bone back in. Cover it loosely with a clean cloth."
                "deformity", "numb_or_cold_limb" ->
                    lines += "Don't try to straighten or move the injured limb. Keep it still and supported."
                "chemical_or_electrical_burn" ->
                    lines += "For an electrical injury, don't touch the person until the power is off. For a chemical on the skin, rinse it with lots of cool running water."
                "large_burn", "sensitive_area_burn" ->
                    lines += "Cool the burn with cool running water. Don't use ice and don't pop blisters."
                "seizure" ->
                    lines += "Move hard objects away, don't hold them down, and don't put anything in their mouth."
                "eye_injury" ->
                    lines += "Don't rub or press on the eye, and don't try to remove anything stuck in it."
                "unconscious", "head_injury" ->
                    lines += "Keep the person still and watch their breathing."
                "chest_pain" ->
                    lines += "Have them sit down and rest while you wait."
            }
        }
        return lines.joinToString(" ")
    }
}
