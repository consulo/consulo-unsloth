/*
 * Copyright 2013-2026 consulo.io
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package consulo.unsloth;

import consulo.ai.AIEffortLevel;
import consulo.ai.AIModel;
import consulo.ai.AIModelCapability;
import consulo.localize.LocalizeValue;
import consulo.unsloth.localize.UnslothLocalize;

import java.util.ArrayList;
import java.util.List;
import java.util.Set;

/**
 * A model of Unsloth Studio - the id is the one of {@code /v1/models}, {@code ollama/qwen4:latest} for example.
 *
 * @author VISTALL
 * @since 2026-12-12
 */
record UnslothModel(String getId,
                    LocalizeValue getDisplayName,
                    int getContextWindow,
                    Set<AIModelCapability> getCapabilities,
                    List<AIEffortLevel> getEffortLevels,
                    LocalizeValue getDescription) implements AIModel {
    static final String EFFORT_OFF = "off";
    static final String EFFORT_ON = "on";

    /**
     * A model Studio is not loaded with - what it can do is told only once it is loaded, most models take tools.
     */
    static UnslothModel notLoaded(String id, String displayName) {
        return new UnslothModel(id,
            LocalizeValue.of(displayName),
            -1,
            Set.of(AIModelCapability.STREAMING, AIModelCapability.TOOL_USE),
            List.of(),
            UnslothLocalize.modelNotLoaded());
    }

    static UnslothModel unknown(String id) {
        return new UnslothModel(id,
            LocalizeValue.of(id),
            -1,
            Set.of(AIModelCapability.STREAMING, AIModelCapability.TOOL_USE),
            List.of(),
            LocalizeValue.empty());
    }

    /**
     * @param effortLevels the levels of thinking Studio tells for the model - empty when it only thinks or not
     * @param alwaysThinks whether the thinking of the model cannot be turned off
     */
    static UnslothModel loaded(String id,
                               String displayName,
                               int contextWindow,
                               Set<AIModelCapability> capabilities,
                               List<String> effortLevels,
                               boolean alwaysThinks) {
        List<AIEffortLevel> efforts = new ArrayList<>();
        if (capabilities.contains(AIModelCapability.THINKING)) {
            if (!alwaysThinks) {
                efforts.add(new AIEffortLevel(EFFORT_OFF, UnslothLocalize.effortOff()));
            }
            if (effortLevels.isEmpty()) {
                efforts.add(new AIEffortLevel(EFFORT_ON, UnslothLocalize.effortOn()));
            }
            for (String level : effortLevels) {
                if (!level.equals("none")) {
                    efforts.add(new AIEffortLevel(level, effortName(level)));
                }
            }
        }
        LocalizeValue description = contextWindow > 0 ? UnslothLocalize.modelLoaded(contextWindow) : LocalizeValue.empty();
        return new UnslothModel(id, LocalizeValue.of(displayName), contextWindow, capabilities, List.copyOf(efforts), description);
    }

    private static LocalizeValue effortName(String level) {
        return switch (level) {
            case "minimal" -> UnslothLocalize.effortMinimal();
            case "low" -> UnslothLocalize.effortLow();
            case "medium" -> UnslothLocalize.effortMedium();
            case "high" -> UnslothLocalize.effortHigh();
            case "xhigh" -> UnslothLocalize.effortXhigh();
            case "max" -> UnslothLocalize.effortMax();
            default -> LocalizeValue.of(level);
        };
    }

    @Override
    public String getProviderTypeId() {
        return UnslothAIProviderType.ID;
    }
}
