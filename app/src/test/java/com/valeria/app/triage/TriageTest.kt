package com.valeria.app.triage

import com.valeria.app.firstaid.FirstAidResponse
import com.valeria.app.llm.TriageSystemPrompt
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class TriageSystemPromptTest {
    /** The app must send the prompt the model was trained with, word for word. */
    @Test fun matchesTrainingPrompt() {
        val f = listOf(File("../training/config/system_prompt.txt"), File("training/config/system_prompt.txt"))
            .first { it.exists() }
        assertEquals(f.readText().trimEnd(), TriageSystemPrompt.TEXT)
    }
}

class TriageResultTest {
    @Test fun parsesCleanJson() {
        val r = TriageResult.parse(
            """{"category":"burn","also":[],"emergency":false,"red_flags":[],"body_part":"hand","clarify":null}"""
        )!!
        assertEquals("burn", r.category)
        assertEquals("hand", r.bodyPart)
        assertNull(r.clarify)
        assertFalse(r.emergency)
    }

    @Test fun toleratesTextAroundTheObject() {
        val r = TriageResult.parse("```json\n{\"category\":\"sprain\",\"also\":[],\"emergency\":false,\"red_flags\":[],\"body_part\":null,\"clarify\":null}\n```")
        assertEquals("sprain", r?.category)
    }

    @Test fun redFlagMakesItAnEmergencyAndUnknownsAreDropped() {
        val r = TriageResult.parse(
            """{"category":"laceration","also":["burn","banana"],"emergency":false,"red_flags":["severe_bleeding","made_up"],"body_part":"arm","clarify":null}"""
        )!!
        assertTrue(r.emergency)
        assertEquals(listOf("severe_bleeding"), r.redFlags)
        assertEquals(listOf("burn"), r.also)
    }

    @Test fun rejectsGarbage() {
        assertNull(TriageResult.parse("Rinse the wound with water."))
        assertNull(TriageResult.parse("""{"category":"stubbed toe"}"""))
        assertNull(TriageResult.parse("{not json"))
    }
}

class RedFlagRulesTest {
    @Test fun bentOrDeformedMeansDeformity() {
        assertTrue("deformity" in RedFlagRules.detect("my arm looks bent"))
        assertTrue("deformity" in RedFlagRules.detect("his finger is deformed"))
        assertFalse("deformity" in RedFlagRules.detect("I bent down and scraped my knee"))
    }

    @Test fun emergencyKeywords() {
        assertTrue("severe_bleeding" in RedFlagRules.detect("it won't stop bleeding"))
        assertTrue("bone_exposed" in RedFlagRules.detect("I can see the bone"))
        assertTrue("unconscious" in RedFlagRules.detect("she passed out after she fell"))
        assertTrue("chemical_or_electrical_burn" in RedFlagRules.detect("I spilled drain cleaner on my hand and it burns"))
        assertTrue("sensitive_area_burn" in RedFlagRules.detect("hot oil burned my face"))
        assertTrue("head_injury" in RedFlagRules.detect("he hit his head and now he's confused"))
        assertTrue("eye_injury" in RedFlagRules.detect("I got glass in my eye"))
    }

    @Test fun routineInjuriesHaveNoFlags() {
        assertTrue(RedFlagRules.detect("I scraped my knee on the sidewalk").isEmpty())
        assertTrue(RedFlagRules.detect("I burned my finger on the stove").isEmpty())
        assertTrue(RedFlagRules.detect("I rolled my ankle playing soccer").isEmpty())
    }
}

class TriageResponderTest {
    private fun result(
        category: String,
        flags: List<String> = emptyList(),
        also: List<String> = emptyList(),
        clarify: String? = null
    ) = TriageResult(category, also, flags.isNotEmpty(), flags, null, clarify)

    @Test fun treatmentTextComesFromTheCards() {
        val r = TriageResponder.respond("I burned my hand on the pan", result("burn"), hadPhoto = false)
        assertEquals(FirstAidResponse.protocolCard("burn"), r.text)
        assertFalse(r.emergency)
    }

    @Test fun rulesAddMissedRedFlags() {
        // The model said sprain with no flags; the user's words say the limb is bent.
        val r = TriageResponder.respond("I fell and my wrist looks bent", result("sprain"), hadPhoto = false)
        assertTrue(r.emergency)
        assertTrue(r.text.startsWith(FirstAidResponse.EMERGENCY_PREFIX))
        assertTrue(r.text.contains("possible broken bone"))
        assertFalse(r.text.contains("remember RICE"))
    }

    @Test fun unclearAsksTheModelsQuestion() {
        val r = TriageResponder.respond("I hurt my arm", result("unclear", clarify = "Is it bleeding, swollen, or bent?"), false)
        assertTrue(r.askedClarifyingQuestion)
        assertEquals("Is it bleeding, swollen, or bent?", r.text)
    }

    @Test fun unclearButEmergencyDoesNotWaitForAnAnswer() {
        val r = TriageResponder.respond("he's not breathing", result("unclear", clarify = "What happened?"), false)
        assertFalse(r.askedClarifyingQuestion)
        assertTrue(r.emergency)
    }

    @Test fun alsoCategoriesGetTheirCards() {
        val r = TriageResponder.respond("cut my finger and burned my hand", result("laceration", also = listOf("burn")), false)
        assertTrue(r.text.contains("bleeding from a cut or scrape"))
        assertTrue(r.text.contains("For a minor burn"))
    }

    @Test fun missingModelFallsBackToRules() {
        val r = TriageResponder.respond("I have a nosebleed", null, hadPhoto = false)
        assertEquals("rules", r.source)
        assertTrue(r.text.contains("For a nosebleed"))
    }

    @Test fun chokingAlwaysFirst() {
        val r = TriageResponder.respond("my son is choking", result("none"), false)
        assertTrue(r.text.contains("abdominal thrusts"))
    }

    @Test fun photoOnlyWithNoInjury() {
        val r = TriageResponder.respond("", result("none"), hadPhoto = true)
        assertTrue(r.text.contains("couldn't see an injury"))
    }
}
