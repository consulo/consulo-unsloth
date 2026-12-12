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

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParseException;
import com.google.gson.JsonParser;
import consulo.ai.AIChatInfo;
import consulo.ai.AIContent;
import consulo.ai.AIMessage;
import consulo.ai.AIRole;
import org.jspecify.annotations.Nullable;

import java.io.IOException;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;

/**
 * The chats of the IDE kept as threads of Unsloth Studio, so they show in Studio too, and the threads of Studio opened
 * in the IDE. The chats of a project of the IDE are the threads of the project of Studio with the same name.
 * <p>
 * Studio keeps a whole answer - its thinking, the tool calls with their results, the text - as one message, while the
 * IDE puts the results of the tools in a message of the user between the turns of the assistant; the messages are
 * turned from the one form to the other both ways.
 *
 * @author VISTALL
 * @since 2026-12-12
 */
final class UnslothChats {
    private static final String DEFAULT_TITLE = "New Chat";
    private static final int TITLE_LENGTH = 80;

    private final UnslothClient myClient;
    /**
     * The project of Studio for a project of the IDE, by server and name - looked up once.
     */
    private final ConcurrentMap<String, String> myProjectIds = new ConcurrentHashMap<>();

    UnslothChats(UnslothClient client) {
        myClient = client;
    }

    List<AIChatInfo> list(String serverUrl, String apiKey, String projectName) throws IOException, InterruptedException {
        String projectId = findProject(serverUrl, apiKey, projectName);
        if (projectId == null) {
            return List.of();
        }
        JsonObject answer = myClient.call("GET", serverUrl, "/api/chat/threads?project_id=" + encode(projectId), apiKey, null);
        List<AIChatInfo> chats = new ArrayList<>();
        JsonArray threads = answer.getAsJsonArray("threads");
        if (threads != null) {
            for (JsonElement element : threads) {
                if (element instanceof JsonObject thread && !bool(thread, "archived")) {
                    chats.add(info(thread));
                }
            }
        }
        chats.sort((first, second) -> second.updated().compareTo(first.updated()));
        return chats;
    }

    @Nullable AIChatInfo find(String serverUrl, String apiKey, String chatId) throws IOException, InterruptedException {
        try {
            return info(myClient.call("GET", serverUrl, "/api/chat/threads/" + encode(chatId), apiKey, null));
        }
        catch (UnslothClient.NotFoundException e) {
            return null;
        }
    }

    /**
     * Starts a thread in the project of Studio - the model is set once the chat answers.
     */
    String create(String serverUrl, String apiKey, String projectName) throws IOException, InterruptedException {
        String chatId = UUID.randomUUID().toString();
        createThread(serverUrl, apiKey, chatId, projectId(serverUrl, apiKey, projectName), "");
        return chatId;
    }

    void rename(String serverUrl, String apiKey, String chatId, String title) throws IOException, InterruptedException {
        JsonObject patch = new JsonObject();
        patch.addProperty("title", title);
        myClient.call("PATCH", serverUrl, "/api/chat/threads/" + encode(chatId), apiKey, patch);
    }

    void delete(String serverUrl, String apiKey, String chatId) throws IOException, InterruptedException {
        JsonArray ids = new JsonArray();
        ids.add(chatId);
        JsonObject body = new JsonObject();
        body.add("ids", ids);
        myClient.call("DELETE", serverUrl, "/api/chat/threads", apiKey, body);
    }

    /**
     * The history of the thread - the branch Studio shows, the one of its newest message.
     */
    List<AIMessage> load(String serverUrl, String apiKey, String chatId) throws IOException, InterruptedException {
        return toIde(branch(messages(serverUrl, apiKey, chatId)));
    }

    private List<JsonObject> messages(String serverUrl, String apiKey, String chatId) throws IOException, InterruptedException {
        JsonObject answer;
        try {
            answer = myClient.call("GET", serverUrl, "/api/chat/threads/" + encode(chatId) + "/messages", apiKey, null);
        }
        catch (UnslothClient.NotFoundException e) {
            return List.of();
        }
        JsonArray list = answer.getAsJsonArray("messages");
        List<JsonObject> messages = new ArrayList<>();
        if (list != null) {
            for (JsonElement element : list) {
                if (element instanceof JsonObject message) {
                    messages.add(message);
                }
            }
        }
        return messages;
    }

    /**
     * Writes the conversation to the thread. The messages Studio has which the conversation begins with stay as they
     * are - with what only Studio shows, the sources and the timings - and the rest of the branch is written anew; an
     * edited history drops the messages after the edit. Other branches of the thread are left alone. A thread which is
     * not there - Studio lost it, or the chat began before it was kept - is made.
     */
    void save(String serverUrl, String apiKey, String chatId, @Nullable String projectName, String modelId, List<AIMessage> history)
        throws IOException, InterruptedException {
        AIChatInfo thread = find(serverUrl, apiKey, chatId);
        List<JsonObject> existing;
        if (thread == null) {
            createThread(serverUrl, apiKey, chatId, projectName == null ? null : projectId(serverUrl, apiKey, projectName), modelId);
            existing = List.of();
        }
        else {
            existing = branch(messages(serverUrl, apiKey, chatId));
        }

        int keep = existing.size();
        List<AIMessage> kept = toIde(existing);
        while (keep > 0 && !continues(history, kept)) {
            keep--;
            kept = toIde(existing.subList(0, keep));
        }

        JsonArray messages = new JsonArray();
        String parentId = null;
        long lastCreatedAt = 0;
        for (JsonObject message : existing.subList(0, keep)) {
            messages.add(message);
            parentId = string(message, "id");
            lastCreatedAt = Math.max(lastCreatedAt, number(message, "createdAt"));
        }
        List<AIMessage> rest = history.subList(kept.size(), history.size());
        long createdAt = Math.max(System.currentTimeMillis() - rest.size(), lastCreatedAt + 1);
        JsonArray written = toStudio(chatId, keep, parentId, createdAt, rest);
        messages.addAll(written);

        Set<String> writtenIds = new HashSet<>();
        for (JsonElement message : written) {
            writtenIds.add(string(message.getAsJsonObject(), "id"));
        }
        JsonArray deleted = new JsonArray();
        for (JsonObject message : existing.subList(keep, existing.size())) {
            if (!writtenIds.contains(string(message, "id"))) {
                deleted.add(string(message, "id"));
            }
        }

        JsonObject body = new JsonObject();
        body.add("messages", messages);
        body.add("deletedMessageIds", deleted);
        myClient.call("PUT", serverUrl, "/api/chat/threads/" + encode(chatId) + "/messages", apiKey, body);

        JsonObject patch = new JsonObject();
        patch.addProperty("modelId", modelId);
        patch.addProperty("updatedAt", System.currentTimeMillis());
        if (thread == null || thread.title().equals(DEFAULT_TITLE) || thread.title().isBlank()) {
            String title = title(history);
            if (title != null) {
                patch.addProperty("title", title);
            }
        }
        myClient.call("PATCH", serverUrl, "/api/chat/threads/" + encode(chatId), apiKey, patch);
    }

    /**
     * Whether the conversation begins with the messages kept, and goes on from them with a message of its own - tool
     * results answer the last message of Studio, which then is written anew with them.
     */
    private static boolean continues(List<AIMessage> history, List<AIMessage> kept) {
        if (kept.size() > history.size() || !history.subList(0, kept.size()).equals(kept)) {
            return false;
        }
        if (kept.size() == history.size()) {
            return true;
        }
        for (AIContent block : history.get(kept.size()).content()) {
            if (block instanceof AIContent.ToolResult) {
                return false;
            }
        }
        return true;
    }

    private void createThread(String serverUrl, String apiKey, String chatId, @Nullable String projectId, String modelId)
        throws IOException, InterruptedException {
        long now = System.currentTimeMillis();
        JsonObject thread = new JsonObject();
        thread.addProperty("id", chatId);
        thread.addProperty("title", DEFAULT_TITLE);
        thread.addProperty("modelType", "base");
        thread.addProperty("modelId", modelId);
        if (projectId != null) {
            thread.addProperty("projectId", projectId);
        }
        thread.addProperty("createdAt", now);
        thread.addProperty("updatedAt", now);
        myClient.call("POST", serverUrl, "/api/chat/threads", apiKey, thread);
    }

    private @Nullable String findProject(String serverUrl, String apiKey, String projectName) throws IOException, InterruptedException {
        String key = serverUrl + "\n" + projectName;
        String known = myProjectIds.get(key);
        if (known != null) {
            return known;
        }
        JsonObject answer = myClient.call("GET", serverUrl, "/api/chat/projects", apiKey, null);
        JsonArray projects = answer.getAsJsonArray("projects");
        if (projects != null) {
            for (JsonElement element : projects) {
                if (element instanceof JsonObject project && !bool(project, "archived") && projectName.equals(string(project, "name"))) {
                    String id = string(project, "id");
                    myProjectIds.put(key, id);
                    return id;
                }
            }
        }
        return null;
    }

    /**
     * The project of Studio named as the project of the IDE, made when there is none.
     */
    private String projectId(String serverUrl, String apiKey, String projectName) throws IOException, InterruptedException {
        String found = findProject(serverUrl, apiKey, projectName);
        if (found != null) {
            return found;
        }
        long now = System.currentTimeMillis();
        JsonObject project = new JsonObject();
        project.addProperty("id", UUID.randomUUID().toString());
        project.addProperty("name", projectName);
        project.addProperty("createdAt", now);
        project.addProperty("updatedAt", now);
        project.addProperty("reuseExisting", true);
        String id = string(myClient.call("POST", serverUrl, "/api/chat/projects", apiKey, project), "id");
        myProjectIds.put(serverUrl + "\n" + projectName, id);
        return id;
    }

    private static AIChatInfo info(JsonObject thread) {
        long updated = number(thread, "modifiedAt");
        if (updated <= 0) {
            updated = number(thread, "updatedAt");
        }
        if (updated <= 0) {
            updated = number(thread, "createdAt");
        }
        String title = string(thread, "title");
        return new AIChatInfo(string(thread, "id"), title.isBlank() ? DEFAULT_TITLE : title, Instant.ofEpochMilli(Math.max(updated, 0)), null);
    }

    private static @Nullable String title(List<AIMessage> history) {
        for (AIMessage message : history) {
            if (message.role() == AIRole.USER) {
                String text = message.getText().strip().replaceAll("\\s+", " ");
                if (!text.isEmpty()) {
                    return text.length() > TITLE_LENGTH ? text.substring(0, TITLE_LENGTH - 1) + "…" : text;
                }
            }
        }
        return null;
    }

    /**
     * The messages from the first to the newest one, through their parents - Studio keeps the edits of a chat as
     * branches.
     */
    private static List<JsonObject> branch(List<JsonObject> messages) {
        if (messages.isEmpty()) {
            return messages;
        }
        Map<String, JsonObject> byId = new HashMap<>();
        JsonObject newest = messages.getFirst();
        for (JsonObject message : messages) {
            byId.put(string(message, "id"), message);
            if (number(message, "createdAt") >= number(newest, "createdAt")) {
                newest = message;
            }
        }
        List<JsonObject> branch = new ArrayList<>();
        Set<String> seen = new HashSet<>();
        JsonObject current = newest;
        while (current != null && seen.add(string(current, "id"))) {
            branch.add(current);
            String parentId = string(current, "parentId");
            current = parentId.isEmpty() ? null : byId.get(parentId);
        }
        Collections.reverse(branch);
        return branch;
    }

    // -- Studio to the IDE

    private static List<AIMessage> toIde(List<JsonObject> messages) {
        List<AIMessage> history = new ArrayList<>();
        for (JsonObject message : messages) {
            if ("assistant".equals(string(message, "role"))) {
                addAssistant(history, message.get("content"));
            }
            else if ("user".equals(string(message, "role"))) {
                addUser(history, userContent(message.get("content")));
            }
        }
        return history;
    }

    private static List<AIContent> userContent(@Nullable JsonElement content) {
        List<AIContent> blocks = new ArrayList<>();
        if (content == null || content.isJsonNull()) {
            return blocks;
        }
        if (content.isJsonPrimitive()) {
            blocks.add(AIContent.text(content.getAsString()));
            return blocks;
        }
        if (!content.isJsonArray()) {
            return blocks;
        }
        for (JsonElement element : content.getAsJsonArray()) {
            if (!(element instanceof JsonObject part)) {
                continue;
            }
            switch (string(part, "type")) {
                case "text" -> blocks.add(AIContent.text(string(part, "text")));
                case "image" -> {
                    AIContent.Image image = image(string(part, "image"));
                    if (image != null) {
                        blocks.add(image);
                    }
                }
                default -> {
                }
            }
        }
        return blocks;
    }

    /**
     * One message of Studio is a turn of the assistant up to each batch of tool results, then the results as a message
     * of the user, then the rest.
     */
    private static void addAssistant(List<AIMessage> history, @Nullable JsonElement content) {
        List<AIContent> turn = new ArrayList<>();
        List<AIContent> results = new ArrayList<>();
        if (content != null && content.isJsonPrimitive()) {
            turn.add(AIContent.text(content.getAsString()));
        }
        else if (content != null && content.isJsonArray()) {
            for (JsonElement element : content.getAsJsonArray()) {
                if (!(element instanceof JsonObject part)) {
                    continue;
                }
                String type = string(part, "type");
                if ((type.equals("text") || type.equals("reasoning")) && !results.isEmpty()) {
                    flush(history, turn, results);
                }
                switch (type) {
                    case "reasoning" -> turn.add(AIContent.thinking(string(part, "text")));
                    case "text" -> turn.add(AIContent.text(string(part, "text")));
                    case "tool-call" -> {
                        String id = string(part, "toolCallId");
                        JsonElement args = part.get("args");
                        String arguments = args == null || args.isJsonNull() ? string(part, "argsText") : args.toString();
                        turn.add(AIContent.toolUse(id, string(part, "toolName"), arguments.isBlank() ? "{}" : arguments));
                        if (part.has("result")) {
                            results.add(AIContent.toolResult(id, resultText(part.get("result")), bool(part, "isError")));
                        }
                    }
                    default -> {
                    }
                }
            }
        }
        flush(history, turn, results);
    }

    private static void flush(List<AIMessage> history, List<AIContent> turn, List<AIContent> results) {
        if (!turn.isEmpty()) {
            history.add(new AIMessage(AIRole.ASSISTANT, turn));
            turn.clear();
        }
        if (!results.isEmpty()) {
            addUser(history, results);
            results.clear();
        }
    }

    /**
     * Tool results followed by what the user wrote are one message of the user for the IDE.
     */
    private static void addUser(List<AIMessage> history, List<AIContent> content) {
        if (content.isEmpty()) {
            return;
        }
        if (!history.isEmpty() && history.getLast().role() == AIRole.USER) {
            List<AIContent> merged = new ArrayList<>(history.getLast().content());
            merged.addAll(content);
            history.set(history.size() - 1, new AIMessage(AIRole.USER, merged));
            return;
        }
        history.add(new AIMessage(AIRole.USER, content));
    }

    private static String resultText(@Nullable JsonElement result) {
        if (result == null || result.isJsonNull()) {
            return "";
        }
        if (result.isJsonPrimitive()) {
            return result.getAsString();
        }
        if (result instanceof JsonObject object && object.has("text")) {
            return string(object, "text");
        }
        return result.toString();
    }

    private static AIContent.@Nullable Image image(String dataUrl) {
        if (!dataUrl.startsWith("data:")) {
            return null;
        }
        int comma = dataUrl.indexOf(',');
        int base64 = dataUrl.indexOf(";base64");
        if (comma < 0 || base64 < 0 || base64 > comma) {
            return null;
        }
        try {
            return AIContent.image(dataUrl.substring("data:".length(), base64), Base64.getDecoder().decode(dataUrl.substring(comma + 1)));
        }
        catch (IllegalArgumentException e) {
            return null;
        }
    }

    // -- the IDE to Studio

    /**
     * @param firstIndex the index the first message has in the branch - the ids of the messages go by it
     */
    private static JsonArray toStudio(String chatId, int firstIndex, @Nullable String firstParentId, long firstCreatedAt, List<AIMessage> history) {
        JsonArray messages = new JsonArray();
        long createdAt = firstCreatedAt;
        String parentId = firstParentId;
        JsonObject assistant = null;
        Map<String, JsonObject> openCalls = new HashMap<>();

        for (AIMessage message : history) {
            if (message.role() == AIRole.ASSISTANT) {
                // a turn after tool results goes on with the answer of the turn before
                if (assistant == null) {
                    assistant = message(chatId, firstIndex + messages.size(), parentId, "assistant", createdAt++);
                    messages.add(assistant);
                    parentId = string(assistant, "id");
                }
                JsonArray parts = assistant.getAsJsonArray("content");
                for (AIContent block : message.content()) {
                    if (block instanceof AIContent.Thinking thinking) {
                        parts.add(part("reasoning", "text", thinking.text()));
                    }
                    else if (block instanceof AIContent.Text text) {
                        parts.add(part("text", "text", text.text()));
                    }
                    else if (block instanceof AIContent.ToolUse toolUse) {
                        JsonObject call = new JsonObject();
                        call.addProperty("type", "tool-call");
                        call.addProperty("toolCallId", toolUse.id());
                        call.addProperty("toolName", toolUse.toolName());
                        call.add("args", arguments(toolUse.argumentsJson()));
                        parts.add(call);
                        openCalls.put(toolUse.id(), call);
                    }
                }
                continue;
            }

            JsonArray parts = new JsonArray();
            for (AIContent block : message.content()) {
                if (block instanceof AIContent.ToolResult result) {
                    JsonObject call = openCalls.remove(result.toolUseId());
                    if (call != null) {
                        call.addProperty("result", result.content());
                        if (result.error()) {
                            call.addProperty("isError", true);
                        }
                    }
                }
                else if (block instanceof AIContent.Text text) {
                    parts.add(part("text", "text", text.text()));
                }
                else if (block instanceof AIContent.Image image) {
                    parts.add(part("image", "image",
                        "data:" + image.mediaType() + ";base64," + Base64.getEncoder().encodeToString(image.data())));
                }
                else if (block instanceof AIContent.Resource resource) {
                    parts.add(part("text", "text", "File " + resource.uri() + ":\n```\n" + resource.text() + "\n```"));
                }
                else if (block instanceof AIContent.ResourceLink link) {
                    parts.add(part("text", "text", "Attached: " + link.uri()));
                }
            }
            if (parts.isEmpty()) {
                // only tool results - the answer goes on in the same message of Studio
                continue;
            }
            JsonObject user = message(chatId, firstIndex + messages.size(), parentId, "user", createdAt++);
            user.add("content", parts);
            messages.add(user);
            parentId = string(user, "id");
            assistant = null;
        }
        return messages;
    }

    private static JsonObject message(String chatId, int index, @Nullable String parentId, String role, long createdAt) {
        JsonObject message = new JsonObject();
        message.addProperty("id", chatId + "-" + index);
        message.addProperty("threadId", chatId);
        if (parentId == null) {
            message.add("parentId", null);
        }
        else {
            message.addProperty("parentId", parentId);
        }
        message.addProperty("role", role);
        message.add("content", new JsonArray());
        message.addProperty("createdAt", createdAt);
        return message;
    }

    private static JsonObject part(String type, String key, String value) {
        JsonObject part = new JsonObject();
        part.addProperty("type", type);
        part.addProperty(key, value);
        return part;
    }

    private static JsonElement arguments(String json) {
        try {
            JsonElement element = JsonParser.parseString(json);
            return element.isJsonObject() ? element : new JsonObject();
        }
        catch (JsonParseException e) {
            return new JsonObject();
        }
    }

    private static String encode(String value) {
        return URLEncoder.encode(value, StandardCharsets.UTF_8).replace("+", "%20");
    }

    private static String string(JsonObject json, String key) {
        JsonElement element = json.get(key);
        return element == null || !element.isJsonPrimitive() ? "" : element.getAsString();
    }

    private static long number(JsonObject json, String key) {
        JsonElement element = json.get(key);
        return element == null || !element.isJsonPrimitive() || !element.getAsJsonPrimitive().isNumber() ? -1 : element.getAsLong();
    }

    private static boolean bool(JsonObject json, String key) {
        JsonElement element = json.get(key);
        return element != null && element.isJsonPrimitive() && element.getAsJsonPrimitive().isBoolean() && element.getAsBoolean();
    }
}
