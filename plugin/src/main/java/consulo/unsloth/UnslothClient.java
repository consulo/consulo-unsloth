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

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParseException;
import com.google.gson.JsonParser;
import consulo.ai.AIContent;
import consulo.ai.AIContextUsage;
import consulo.ai.AIMessage;
import consulo.ai.AIModel;
import consulo.ai.AIModelCapability;
import consulo.ai.AIRequest;
import consulo.ai.AIResponse;
import consulo.ai.AIRole;
import consulo.ai.AIStopReason;
import consulo.ai.AIStreamListener;
import consulo.ai.AITool;
import consulo.ai.AIUsage;
import consulo.localize.LocalizeValue;
import consulo.unsloth.localize.UnslothLocalize;
import org.jspecify.annotations.Nullable;

import java.io.BufferedReader;
import java.io.Closeable;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.ConnectException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.net.http.HttpTimeoutException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.Base64;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;
import java.util.UUID;
import java.util.function.Consumer;

/**
 * The API of Unsloth Studio - its own routes tell the models and what the loaded one can do, chats go through its
 * OpenAI-compatible {@code /v1/chat/completions}. Blocking calls, made on a background thread by the callers.
 *
 * @author VISTALL
 * @since 2026-12-12
 */
final class UnslothClient {
    static final String DEFAULT_URL = "http://localhost:8888";
    static final String URL_OPTION = "url";

    private static final Duration CONNECT_TIMEOUT = Duration.ofSeconds(10);
    private static final Duration SHORT_TIMEOUT = Duration.ofSeconds(30);
    /**
     * Files a message points to are read into it up to this size - the server cannot read them itself.
     */
    private static final long MAX_ATTACHED_FILE = 512 * 1024;
    private static final String DATA_PREFIX = "data:";

    private final HttpClient myHttpClient = HttpClient.newBuilder()
        .connectTimeout(CONNECT_TIMEOUT)
        .followRedirects(HttpClient.Redirect.NORMAL)
        .build();
    private final Gson myGson = new Gson();

    static String serverUrl(Map<String, String> options) {
        String url = options.getOrDefault(URL_OPTION, "").strip();
        if (url.isEmpty()) {
            return DEFAULT_URL;
        }
        String withScheme = url.contains("://") ? url : "http://" + url;
        return withScheme.endsWith("/") ? withScheme.substring(0, withScheme.length() - 1) : withScheme;
    }

    /**
     * Whether Studio runs at the URL - the only route which needs no key.
     */
    void health(String serverUrl) throws IOException, InterruptedException {
        JsonObject answer = get(serverUrl, "/api/health", null);
        String status = string(answer, "status", "");
        if (!status.equals("healthy")) {
            throw new IOException(UnslothLocalize.errorServer(200, status.isEmpty() ? answer.toString() : status).get());
        }
    }

    /**
     * The chat models of Studio. What a model can do is told only for the loaded ones, by the status of the server.
     */
    List<UnslothModel> models(String serverUrl, String apiKey) throws IOException, InterruptedException {
        JsonObject list = get(serverUrl, "/v1/models", apiKey);
        JsonArray data = list.getAsJsonArray("data");
        List<UnslothModel> models = new ArrayList<>();
        if (data == null) {
            return models;
        }

        JsonObject status = null;
        for (JsonElement element : data) {
            if (!(element instanceof JsonObject json)) {
                continue;
            }
            String id = string(json, "id", "");
            if (id.isEmpty()) {
                continue;
            }
            boolean loaded = bool(json, "loaded");
            LocalizeValue displayName = displayName(json, id, loaded);
            if (!loaded) {
                models.add(UnslothModel.notLoaded(id, displayName));
                continue;
            }

            if (status == null) {
                try {
                    status = get(serverUrl, "/v1/status", apiKey);
                }
                catch (IOException e) {
                    status = new JsonObject();
                }
            }
            if (bool(status, "is_diffusion") || bool(status, "is_audio") && !bool(status, "has_audio_input")) {
                continue;
            }
            int contextWindow = integer(json, "context_length");
            if (contextWindow <= 0) {
                contextWindow = integer(status, "context_length");
            }

            Set<AIModelCapability> capabilities = EnumSet.of(AIModelCapability.STREAMING);
            if (bool(status, "supports_tools")) {
                capabilities.add(AIModelCapability.TOOL_USE);
            }
            if (bool(status, "is_vision")) {
                capabilities.add(AIModelCapability.VISION);
            }
            if (bool(status, "supports_reasoning")) {
                capabilities.add(AIModelCapability.THINKING);
            }
            List<String> effortLevels = new ArrayList<>();
            JsonArray levels = status.getAsJsonArray("reasoning_effort_levels");
            if (levels != null) {
                for (JsonElement level : levels) {
                    if (level.isJsonPrimitive()) {
                        effortLevels.add(level.getAsString());
                    }
                }
            }
            models.add(UnslothModel.loaded(id, displayName, contextWindow, capabilities, effortLevels,
                bool(status, "reasoning_always_on")));
        }
        return models;
    }

    /**
     * The name of the model with its quant - Studio lists a GGUF repo with several quants on disk once more per quant,
     * as {@code <id>:<quant>} with the same display name, so the quant is the only difference to show.
     * The row of the repo itself tells the quant only when it is loaded - else it is just the first one on disk.
     */
    private static LocalizeValue displayName(JsonObject json, String id, boolean loaded) {
        String name = string(json, "display_name", id);
        String quant = string(json, "quant", "");
        if (quant.isEmpty() || name.toLowerCase(Locale.ROOT).endsWith(quant.toLowerCase(Locale.ROOT))) {
            return LocalizeValue.of(name);
        }
        String pin = ":" + quant;
        boolean pinned = id.regionMatches(true, id.length() - pin.length(), pin, 0, pin.length());
        if (!pinned && !loaded) {
            return LocalizeValue.of(name);
        }
        return UnslothLocalize.modelNameWithQuant(name, quant);
    }

    /**
     * Sends the conversation and streams the answer to the listener.
     *
     * @param onOpen given the stream of the answer as soon as it is open, so a cancelled request can close it
     */
    AIResponse chat(String serverUrl,
                    String apiKey,
                    AIRequest request,
                    @Nullable AIStreamListener listener,
                    Consumer<Closeable> onOpen) throws IOException, InterruptedException {
        AIModel model = request.getModel();
        JsonObject body = new JsonObject();
        body.addProperty("model", model.getId());
        body.addProperty("stream", true);
        JsonObject streamOptions = new JsonObject();
        streamOptions.addProperty("include_usage", true);
        body.add("stream_options", streamOptions);
        body.add("messages", messages(request));

        if (!request.getTools().isEmpty() && model.hasCapability(AIModelCapability.TOOL_USE)) {
            // the tools of the IDE run in the IDE - Studio only passes them to the model without enable_tools
            body.add("tools", tools(request.getTools()));
        }
        if (request.getTemperature() >= 0) {
            body.addProperty("temperature", request.getTemperature());
        }
        if (request.getMaxTokens() > 0) {
            body.addProperty("max_tokens", request.getMaxTokens());
        }

        String effort = request.getEffort();
        if (effort != null && model.hasCapability(AIModelCapability.THINKING)) {
            switch (effort) {
                case UnslothModel.EFFORT_OFF -> body.addProperty("enable_thinking", false);
                case UnslothModel.EFFORT_ON -> body.addProperty("enable_thinking", true);
                default -> {
                    body.addProperty("enable_thinking", true);
                    body.addProperty("reasoning_effort", effort);
                }
            }
        }

        HttpRequest httpRequest = request(serverUrl, "/v1/chat/completions", apiKey)
            .header("Content-Type", "application/json")
            .header("Accept", "text/event-stream")
            .POST(HttpRequest.BodyPublishers.ofString(myGson.toJson(body), StandardCharsets.UTF_8))
            .build();
        HttpResponse<InputStream> response = exchange(httpRequest, HttpResponse.BodyHandlers.ofInputStream());

        StringBuilder text = new StringBuilder();
        StringBuilder thinking = new StringBuilder();
        // a call comes in pieces, the index of the call telling which pieces are one
        Map<Integer, ToolCallBuilder> toolCalls = new TreeMap<>();
        String finishReason = "";
        int inputTokens = -1;
        int outputTokens = -1;
        int cachedTokens = -1;

        try (InputStream stream = response.body()) {
            onOpen.accept(stream);
            if (response.statusCode() != 200) {
                throw failure(response.statusCode(), new String(stream.readAllBytes(), StandardCharsets.UTF_8));
            }

            BufferedReader reader = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8));
            String line;
            while ((line = reader.readLine()) != null) {
                if (!line.startsWith(DATA_PREFIX)) {
                    continue;
                }
                String data = line.substring(DATA_PREFIX.length()).strip();
                if (data.equals("[DONE]")) {
                    break;
                }
                if (data.isEmpty()) {
                    continue;
                }
                JsonObject chunk = parse(data);
                if (chunk.get("error") instanceof JsonObject error) {
                    throw new IOException(string(error, "message", error.toString()));
                }

                JsonArray choices = chunk.getAsJsonArray("choices");
                if (choices != null && !choices.isEmpty() && choices.get(0) instanceof JsonObject choice) {
                    if (choice.get("delta") instanceof JsonObject delta) {
                        String thought = string(delta, "reasoning_content", "");
                        if (!thought.isEmpty()) {
                            thinking.append(thought);
                            if (listener != null) {
                                listener.onThinkingDelta(thought);
                            }
                        }
                        String content = string(delta, "content", "");
                        if (!content.isEmpty()) {
                            text.append(content);
                            if (listener != null) {
                                listener.onTextDelta(content);
                            }
                        }
                        JsonArray calls = delta.getAsJsonArray("tool_calls");
                        if (calls != null) {
                            for (JsonElement call : calls) {
                                if (call instanceof JsonObject callJson) {
                                    int index = integer(callJson, "index");
                                    toolCalls.computeIfAbsent(Math.max(index, 0), key -> new ToolCallBuilder()).append(callJson);
                                }
                            }
                        }
                    }
                    String reason = string(choice, "finish_reason", "");
                    if (!reason.isEmpty()) {
                        finishReason = reason;
                    }
                }

                if (chunk.get("usage") instanceof JsonObject usage) {
                    inputTokens = integer(usage, "prompt_tokens");
                    outputTokens = integer(usage, "completion_tokens");
                    if (usage.get("prompt_tokens_details") instanceof JsonObject details) {
                        cachedTokens = integer(details, "cached_tokens");
                    }
                }
            }
        }

        List<AIContent.ToolUse> toolUses = new ArrayList<>();
        for (ToolCallBuilder call : toolCalls.values()) {
            AIContent.ToolUse toolUse = call.build();
            toolUses.add(toolUse);
            if (listener != null) {
                listener.onToolUse(toolUse);
            }
        }

        if (listener != null && model.getContextWindow() > 0 && inputTokens >= 0) {
            listener.onContextUsage(new AIContextUsage(inputTokens + Math.max(outputTokens, 0), model.getContextWindow(), null, null));
        }

        List<AIContent> content = new ArrayList<>();
        if (!thinking.isEmpty()) {
            content.add(AIContent.thinking(thinking.toString()));
        }
        if (!text.isEmpty()) {
            content.add(AIContent.text(text.toString()));
        }
        content.addAll(toolUses);

        AIStopReason stopReason;
        if (!toolUses.isEmpty()) {
            stopReason = AIStopReason.TOOL_USE;
        }
        else if ("length".equals(finishReason)) {
            stopReason = AIStopReason.MAX_TOKENS;
        }
        else {
            stopReason = AIStopReason.END_TURN;
        }
        return new AIResponse(new AIMessage(AIRole.ASSISTANT, content), stopReason, new AIUsage(inputTokens, outputTokens, cachedTokens));
    }

    /**
     * A tool call put together from the pieces of the stream - the first one has the id and the name, the arguments
     * come in parts.
     */
    private static final class ToolCallBuilder {
        private String myId = "";
        private String myName = "";
        private final StringBuilder myArguments = new StringBuilder();

        void append(JsonObject piece) {
            String id = string(piece, "id", "");
            if (!id.isEmpty()) {
                myId = id;
            }
            if (piece.get("function") instanceof JsonObject function) {
                String name = string(function, "name", "");
                if (!name.isEmpty()) {
                    myName = name;
                }
                myArguments.append(string(function, "arguments", ""));
            }
        }

        AIContent.ToolUse build() {
            String arguments = myArguments.toString().strip();
            return AIContent.toolUse(myId.isEmpty() ? "call_" + UUID.randomUUID() : myId, myName, arguments.isEmpty() ? "{}" : arguments);
        }
    }

    private static JsonArray messages(AIRequest request) {
        JsonArray messages = new JsonArray();
        String systemPrompt = request.getSystemPrompt();
        if (systemPrompt != null && !systemPrompt.isBlank()) {
            messages.add(message("system", systemPrompt));
        }
        for (AIMessage message : request.getMessages()) {
            if (message.role() == AIRole.ASSISTANT) {
                messages.add(assistantMessage(message));
            }
            else {
                addUserMessages(messages, message);
            }
        }
        return messages;
    }

    private static JsonObject assistantMessage(AIMessage message) {
        StringBuilder text = new StringBuilder();
        JsonArray calls = new JsonArray();
        for (AIContent block : message.content()) {
            if (block instanceof AIContent.Text value) {
                text.append(value.text());
            }
            else if (block instanceof AIContent.ToolUse toolUse) {
                JsonObject function = new JsonObject();
                function.addProperty("name", toolUse.toolName());
                function.addProperty("arguments", toolUse.argumentsJson());
                JsonObject call = new JsonObject();
                call.addProperty("id", toolUse.id());
                call.addProperty("type", "function");
                call.add("function", function);
                calls.add(call);
            }
            // the thinking of past turns is left out - Studio drops it from the prompt anyway
        }
        JsonObject json = new JsonObject();
        json.addProperty("role", "assistant");
        if (text.isEmpty() && !calls.isEmpty()) {
            json.add("content", null);
        }
        else {
            json.addProperty("content", text.toString());
        }
        if (!calls.isEmpty()) {
            json.add("tool_calls", calls);
        }
        return json;
    }

    /**
     * A user turn - tool results go as messages of their own, before the text of the user.
     */
    private static void addUserMessages(JsonArray messages, AIMessage message) {
        StringBuilder text = new StringBuilder();
        JsonArray images = new JsonArray();
        for (AIContent block : message.content()) {
            if (block instanceof AIContent.Text value) {
                text.append(value.text());
            }
            else if (block instanceof AIContent.ToolResult result) {
                JsonObject json = message("tool", result.error() ? "Error: " + result.content() : result.content());
                json.addProperty("tool_call_id", result.toolUseId());
                messages.add(json);
            }
            else if (block instanceof AIContent.Image image) {
                JsonObject url = new JsonObject();
                url.addProperty("url", "data:" + image.mediaType() + ";base64," + Base64.getEncoder().encodeToString(image.data()));
                JsonObject part = new JsonObject();
                part.addProperty("type", "image_url");
                part.add("image_url", url);
                images.add(part);
            }
            else if (block instanceof AIContent.Resource resource) {
                appendFile(text, resource.uri(), resource.text());
            }
            else if (block instanceof AIContent.ResourceLink link) {
                appendFile(text, link.uri(), readFile(link.uri()));
            }
        }
        if (text.isEmpty() && images.isEmpty()) {
            return;
        }
        if (images.isEmpty()) {
            messages.add(message("user", text.toString()));
            return;
        }
        JsonArray parts = new JsonArray();
        if (!text.isEmpty()) {
            JsonObject part = new JsonObject();
            part.addProperty("type", "text");
            part.addProperty("text", text.toString());
            parts.add(part);
        }
        parts.addAll(images);
        JsonObject json = new JsonObject();
        json.addProperty("role", "user");
        json.add("content", parts);
        messages.add(json);
    }

    private static void appendFile(StringBuilder text, String uri, @Nullable String content) {
        if (!text.isEmpty()) {
            text.append("\n\n");
        }
        if (content == null) {
            text.append("Attached: ").append(uri);
            return;
        }
        text.append("File ").append(uri).append(":\n```\n").append(content).append("\n```");
    }

    private static @Nullable String readFile(String uri) {
        try {
            Path path = Path.of(URI.create(uri));
            if (!Files.isRegularFile(path) || Files.size(path) > MAX_ATTACHED_FILE) {
                return null;
            }
            return Files.readString(path);
        }
        catch (IOException | RuntimeException e) {
            return null;
        }
    }

    private static JsonArray tools(List<AITool> tools) {
        JsonArray array = new JsonArray();
        for (AITool tool : tools) {
            JsonObject function = new JsonObject();
            function.addProperty("name", tool.getName());
            function.addProperty("description", tool.getDescription());
            function.add("parameters", parseOrEmpty(tool.getInputSchema()));
            JsonObject json = new JsonObject();
            json.addProperty("type", "function");
            json.add("function", function);
            array.add(json);
        }
        return array;
    }

    private static JsonObject message(String role, String content) {
        JsonObject json = new JsonObject();
        json.addProperty("role", role);
        json.addProperty("content", content);
        return json;
    }

    private JsonObject get(String serverUrl, String path, @Nullable String apiKey) throws IOException, InterruptedException {
        return call("GET", serverUrl, path, apiKey, null);
    }

    /**
     * A call of the JSON API of Studio - a missing thing fails with {@link NotFoundException}.
     */
    JsonObject call(String method, String serverUrl, String path, @Nullable String apiKey, @Nullable JsonElement body)
        throws IOException, InterruptedException {
        HttpRequest.Builder builder = request(serverUrl, path, apiKey).timeout(SHORT_TIMEOUT);
        if (body == null) {
            builder.method(method, HttpRequest.BodyPublishers.noBody());
        }
        else {
            builder.header("Content-Type", "application/json")
                .method(method, HttpRequest.BodyPublishers.ofString(myGson.toJson(body), StandardCharsets.UTF_8));
        }
        HttpResponse<String> response = exchange(builder.build(), HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
        if (response.statusCode() == 404) {
            throw new NotFoundException(String.valueOf(failure(404, response.body()).getMessage()));
        }
        if (response.statusCode() != 200) {
            throw failure(response.statusCode(), response.body());
        }
        return response.body().isBlank() ? new JsonObject() : parse(response.body());
    }

    /**
     * Studio does not know the thing asked for.
     */
    static final class NotFoundException extends IOException {
        NotFoundException(String message) {
            super(message);
        }
    }

    /**
     * Sends the request - a server which is not there fails with a message saying so, the exception of the client has none.
     */
    private <T> HttpResponse<T> exchange(HttpRequest request, HttpResponse.BodyHandler<T> handler) throws IOException, InterruptedException {
        try {
            return myHttpClient.send(request, handler);
        }
        catch (ConnectException e) {
            URI uri = request.uri();
            throw new IOException(UnslothLocalize.errorNoAnswer(uri.getScheme() + "://" + uri.getAuthority()).get(), e);
        }
        catch (HttpTimeoutException e) {
            throw new IOException(UnslothLocalize.errorTimeout(request.uri().getAuthority()).get(), e);
        }
    }

    private static HttpRequest.Builder request(String serverUrl, String path, @Nullable String apiKey) throws IOException {
        HttpRequest.Builder builder;
        try {
            builder = HttpRequest.newBuilder(URI.create(serverUrl + path));
        }
        catch (IllegalArgumentException e) {
            throw new IOException("Wrong server URL " + serverUrl, e);
        }
        if (apiKey != null && !apiKey.isBlank()) {
            builder.header("Authorization", "Bearer " + apiKey.strip());
        }
        return builder;
    }

    /**
     * Studio answers a failure with {@code {"error": {"message": ...}}}, its own routes with {@code {"detail": ...}}.
     */
    private static IOException failure(int status, String body) {
        String message = body.strip();
        try {
            JsonObject json = JsonParser.parseString(body).getAsJsonObject();
            if (json.get("error") instanceof JsonObject error) {
                message = string(error, "message", message);
            }
            else {
                message = string(json, "detail", string(json, "error", message));
            }
        }
        catch (RuntimeException ignored) {
            // not JSON - the body as it is
        }
        return new IOException(UnslothLocalize.errorServer(status, message).get());
    }

    private static JsonObject parse(String text) throws IOException {
        try {
            return JsonParser.parseString(text).getAsJsonObject();
        }
        catch (JsonParseException | IllegalStateException e) {
            throw new IOException("Unexpected answer of Unsloth Studio: " + text, e);
        }
    }

    private static JsonElement parseOrEmpty(String json) {
        try {
            return JsonParser.parseString(json);
        }
        catch (JsonParseException e) {
            return new JsonObject();
        }
    }

    private static String string(JsonObject json, String key, String defaultValue) {
        JsonElement element = json.get(key);
        return element == null || !element.isJsonPrimitive() ? defaultValue : element.getAsString();
    }

    private static int integer(JsonObject json, String key) {
        JsonElement element = json.get(key);
        return element == null || !element.isJsonPrimitive() || !element.getAsJsonPrimitive().isNumber() ? -1 : element.getAsInt();
    }

    private static boolean bool(JsonObject json, String key) {
        JsonElement element = json.get(key);
        return element != null && element.isJsonPrimitive() && element.getAsJsonPrimitive().isBoolean() && element.getAsBoolean();
    }
}
