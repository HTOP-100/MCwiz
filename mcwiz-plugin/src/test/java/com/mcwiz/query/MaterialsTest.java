package com.mcwiz.query;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class MaterialsTest {
    private static final Set<String> INDEX = Set.of("wood_planks", "wool", "stone_bricks", "hopper", "<other>");
    private final Materials materials = new Materials(
            Map.of("oak_planks", "wood_planks", "spruce_planks", "wood_planks", "white_wool", "wool",
                    "hopper", "hopper", "stone_bricks", "stone_bricks", "sulfur_bricks", "<other>",
                    "mossy_stone_bricks", "mossy_stone_bricks"),
            Map.of("redstone", List.of("hopper", "observer")));

    @Test
    void aBlockIsLookedUpUnderTheMaterialItIsCountedAs() {
        assertTrue(materials.resolve("oak_planks", INDEX).contains("wood_planks"));
        assertTrue(materials.resolve("minecraft:White_Wool", INDEX).contains("wool"));
        assertEquals(Set.of("hopper"), materials.resolve("hopper", INDEX));
    }

    @Test
    void aMaterialOfTheIndexCanBeNamedDirectly() {
        assertEquals(Set.of("wood_planks"), materials.resolve("wood_planks", INDEX));
    }

    @Test
    void aGroupStandsForItsMembers() {
        assertEquals(Set.of("hopper", "observer"), materials.resolve("#redstone", INDEX));
        assertTrue(assertThrows(IllegalArgumentException.class, () -> materials.resolve("#shiny", INDEX))
                .getMessage().contains("#redstone"));
    }

    @Test
    void aPatternMatchesBlocksAndMaterials() {
        Set<String> bricks = materials.resolve("*brick*", INDEX);

        assertTrue(bricks.contains("stone_bricks") && bricks.contains("mossy_stone_bricks") && bricks.contains("<other>"));
        assertFalse(bricks.contains("wool"));
        assertEquals(Set.of("wood_planks"), materials.resolve("*_planks", INDEX));
    }

    @Test
    void aBlockTheDetectorDoesNotTellApartIsOther() {
        assertTrue(materials.resolve("sulfur_bricks", INDEX).contains("<other>"));
    }

    @Test
    void anUnknownNameIsAnError() {
        assertThrows(IllegalArgumentException.class, () -> materials.resolve("unobtainium", INDEX));
    }

    @Test
    void theShippedTableKnowsWhatTheRulesOfThePythonSideSay() throws Exception {
        Materials shipped = Materials.load();

        assertTrue(shipped.resolve("oak_planks", Set.of()).contains("wood_planks"));
        assertTrue(shipped.resolve("poplar_log", Set.of()).contains("wood_log"));
        assertTrue(shipped.resolve("chain", Set.of()).contains("iron_chain"));
        assertTrue(shipped.resolve("#redstone", Set.of()).contains("observer"));
        assertTrue(shipped.groupNames().containsAll(List.of("redstone", "storage", "glass", "wood")));
    }
}
