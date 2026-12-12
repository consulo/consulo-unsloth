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

import consulo.ai.AIChatInfo;
import consulo.ai.AIMessage;
import consulo.ai.AIModel;
import consulo.ai.AIProvider;
import consulo.ai.AIProviderTable;
import consulo.ai.AIProviderType;
import consulo.ai.AIProviderTypeWithChats;
import consulo.ai.AIRequest;
import consulo.ai.AIResponse;
import consulo.ai.AIStreamListener;
import consulo.annotation.component.ExtensionImpl;
import consulo.application.concurrent.ApplicationConcurrency;
import consulo.disposer.Disposable;
import consulo.localize.LocalizeValue;
import consulo.logging.Logger;
import consulo.project.Project;
import consulo.ui.Component;
import consulo.ui.annotation.RequiredUIAccess;
import consulo.ui.image.Image;
import consulo.unsloth.icon.UnslothIconGroup;
import consulo.unsloth.localize.UnslothLocalize;
import jakarta.inject.Inject;
import jakarta.inject.Provider;
import jakarta.inject.Singleton;
import org.jspecify.annotations.Nullable;

import java.io.Closeable;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.Executor;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Unsloth Studio - the models of a Studio, local or remote, through its API. Every account names a Studio and holds a
 * key made in Settings > API of it; the models are the ones the Studios of the accounts tell. The chats are kept as
 * threads of Studio, so a chat of the IDE shows in Studio, and a chat of Studio opens in the IDE.
 *
 * @author VISTALL
 * @since 2026-12-12
 */
@ExtensionImpl
@Singleton
public class UnslothAIProviderType implements AIProviderTypeWithChats {
    public static final String ID = "unsloth";

    private static final long RETRY_INTERVAL_MS = 10_000;
    private static final Logger LOG = Logger.getInstance(UnslothAIProviderType.class);

    private final ApplicationConcurrency myApplicationConcurrency;
    private final Provider<AIProviderTable> myProviderTable;
    private final UnslothClient myClient = new UnslothClient();
    private final UnslothChats myChats = new UnslothChats(myClient);
    /**
     * The project of the IDE a chat belongs to - a chat whose thread Studio lost is kept again in its project.
     */
    private final ConcurrentMap<String, String> myChatProjects = new ConcurrentHashMap<>();
    private final AtomicLong myLastLoad = new AtomicLong();

    private volatile List<AIModel> myModels = List.of();
    private volatile CompletableFuture<List<AIModel>> myLoading = CompletableFuture.completedFuture(List.of());

    @Inject
    public UnslothAIProviderType(ApplicationConcurrency applicationConcurrency, Provider<AIProviderTable> providerTable) {
        myApplicationConcurrency = applicationConcurrency;
        myProviderTable = providerTable;
    }

    @Override
    public String getId() {
        return ID;
    }

    @Override
    public LocalizeValue getDisplayName() {
        return UnslothLocalize.providerName();
    }

    @Override
    public Image getIcon() {
        return UnslothIconGroup.unsloth();
    }

    /**
     * The models the Studios told last. While there are none - no account with a key yet, or Studio was not running -
     * the Studios are asked again, now and then.
     */
    @Override
    public List<AIModel> getModels() {
        List<AIModel> models = myModels;
        if (models.isEmpty() && myLoading.isDone()) {
            long now = System.currentTimeMillis();
            long last = myLastLoad.get();
            if (now - last >= RETRY_INTERVAL_MS && myLastLoad.compareAndSet(last, now)) {
                loadModels();
            }
        }
        return models;
    }

    @Override
    public CompletableFuture<List<AIModel>> loadModels() {
        myLastLoad.set(System.currentTimeMillis());

        Map<String, CompletableFuture<@Nullable String>> servers = new LinkedHashMap<>();
        for (AIProvider provider : myProviderTable.get().getProviders()) {
            if (provider.getType() == this) {
                servers.putIfAbsent(UnslothClient.serverUrl(provider.getOptions()), provider.getApiKey());
            }
        }

        CompletableFuture<List<AIModel>> loading = CompletableFuture.allOf(servers.values().toArray(CompletableFuture[]::new))
            .handle((ignored, error) -> null)
            .thenApplyAsync(ignored -> {
                List<AIModel> models = fetchModels(servers);
                myModels = models;
                return models;
            }, executor());
        myLoading = loading;
        return loading;
    }

    private List<AIModel> fetchModels(Map<String, CompletableFuture<@Nullable String>> servers) {
        Map<String, AIModel> models = new LinkedHashMap<>();
        IOException failure = null;
        for (Map.Entry<String, CompletableFuture<@Nullable String>> server : servers.entrySet()) {
            String apiKey = server.getValue().isCompletedExceptionally() ? null : server.getValue().join();
            if (apiKey == null || apiKey.isBlank()) {
                continue;
            }
            try {
                for (UnslothModel model : myClient.models(server.getKey(), apiKey)) {
                    models.putIfAbsent(model.getId(), model);
                }
            }
            catch (IOException e) {
                failure = e;
            }
            catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new CompletionException(e);
            }
        }
        if (models.isEmpty() && failure != null) {
            throw new CompletionException(failure);
        }
        return new ArrayList<>(models.values());
    }

    /**
     * A kept id stands for a model also before Studio told the models - Studio says itself when it is not loaded.
     */
    @Override
    public @Nullable AIModel resolveModel(List<AIModel> models, String id) {
        AIModel model = AIProviderTypeWithChats.super.resolveModel(models, id);
        if (model != null) {
            return model;
        }
        return id.isEmpty() ? null : UnslothModel.unknown(id);
    }

    @Override
    public CompletableFuture<AIResponse> chat(AIProvider provider, AIRequest request, @Nullable AIStreamListener listener) {
        String serverUrl = UnslothClient.serverUrl(provider.getOptions());
        CompletableFuture<AIResponse> result = new CompletableFuture<>();
        List<Closeable> streams = new CopyOnWriteArrayList<>();
        // cancelling closes the answer being read, which ends the request on the server too
        result.whenComplete((response, error) -> {
            if (result.isCancelled()) {
                streams.forEach(UnslothAIProviderType::closeQuietly);
            }
        });

        provider.getApiKey().whenCompleteAsync((apiKey, keyError) -> {
            if (result.isDone()) {
                return;
            }
            String key = keyError == null && apiKey != null ? apiKey : "";
            try {
                AIResponse response = myClient.chat(serverUrl, key, request, listener, stream -> {
                    streams.add(stream);
                    if (result.isCancelled()) {
                        closeQuietly(stream);
                    }
                });
                saveChat(serverUrl, key, request, response);
                result.complete(response);
            }
            catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                result.completeExceptionally(e);
            }
            catch (Throwable e) {
                result.completeExceptionally(e);
            }
        }, executor());
        return result;
    }

    /**
     * The conversation with its new answer goes to the thread of Studio - a failure there leaves the answer as it is.
     */
    private void saveChat(String serverUrl, String apiKey, AIRequest request, AIResponse response) throws InterruptedException {
        String chatId = request.getSessionId();
        if (chatId == null) {
            return;
        }
        List<AIMessage> history = new ArrayList<>(request.getMessages());
        history.add(response.message());
        try {
            myChats.save(serverUrl, apiKey, chatId, myChatProjects.get(chatId), request.getModel().getId(), history);
        }
        catch (IOException e) {
            LOG.warn("The chat " + chatId + " was not kept in Unsloth Studio: " + e.getMessage());
        }
    }

    @Override
    public CompletableFuture<String> newChat(AIProvider provider, Project project, @Nullable Path workingDirectory) {
        String projectName = project.getName();
        return withKey(provider, (serverUrl, apiKey) -> {
            String chatId = myChats.create(serverUrl, apiKey, projectName);
            myChatProjects.put(chatId, projectName);
            return chatId;
        });
    }

    /**
     * The threads of the project of Studio named as the project.
     */
    @Override
    public CompletableFuture<List<AIChatInfo>> getChats(AIProvider provider, Project project) {
        // the chat tree lists the chats first - the models are asked for then, to be there once a chat opens
        getModels();
        String projectName = project.getName();
        return withKey(provider, (serverUrl, apiKey) -> {
            List<AIChatInfo> chats = myChats.list(serverUrl, apiKey, projectName);
            for (AIChatInfo chat : chats) {
                myChatProjects.put(chat.id(), projectName);
            }
            return chats;
        });
    }

    @Override
    public CompletableFuture<@Nullable AIChatInfo> getChat(AIProvider provider, Project project, String chatId) {
        return this.<@Nullable AIChatInfo>withKey(provider, (serverUrl, apiKey) -> myChats.find(serverUrl, apiKey, chatId));
    }

    @Override
    public CompletableFuture<List<AIMessage>> loadChat(AIProvider provider, Project project, String chatId) {
        myChatProjects.putIfAbsent(chatId, project.getName());
        return withKey(provider, (serverUrl, apiKey) -> myChats.load(serverUrl, apiKey, chatId));
    }

    @Override
    public CompletableFuture<?> renameChat(AIProvider provider, Project project, String chatId, String title) {
        return this.<@Nullable Void>withKey(provider, (serverUrl, apiKey) -> {
            myChats.rename(serverUrl, apiKey, chatId, title);
            return null;
        });
    }

    @Override
    public CompletableFuture<?> deleteChat(AIProvider provider, Project project, String chatId) {
        myChatProjects.remove(chatId);
        return this.<@Nullable Void>withKey(provider, (serverUrl, apiKey) -> {
            myChats.delete(serverUrl, apiKey, chatId);
            return null;
        });
    }

    private interface StudioCall<T extends @Nullable Object> {
        T call(String serverUrl, String apiKey) throws IOException, InterruptedException;
    }

    /**
     * Runs the call against the Studio of the account, with its key, on a background thread.
     */
    private <T extends @Nullable Object> CompletableFuture<T> withKey(AIProvider provider, StudioCall<T> call) {
        String serverUrl = UnslothClient.serverUrl(provider.getOptions());
        return provider.getApiKey().thenApplyAsync(apiKey -> {
            if (apiKey == null || apiKey.isBlank()) {
                throw new CompletionException(new IOException("The Unsloth account " + provider.getName() + " has no API key"));
            }
            try {
                return call.call(serverUrl, apiKey);
            }
            catch (IOException e) {
                throw new CompletionException(e);
            }
            catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new CompletionException(e);
            }
        }, executor());
    }

    /**
     * Every route of the API but the health check wants a key of Studio.
     */
    @Override
    public boolean requiresApiKey() {
        return true;
    }

    @Override
    public LocalizeValue getApiKeyLabel() {
        return UnslothLocalize.labelApiKey();
    }

    @RequiredUIAccess
    @Override
    public @Nullable Component createAccountComponent(Map<String, String> options, Disposable uiDisposable) {
        return new UnslothAccountComponent(myClient, executor(), options, uiDisposable).getComponent();
    }

    private Executor executor() {
        return myApplicationConcurrency.executor();
    }

    private static void closeQuietly(Closeable closeable) {
        try {
            closeable.close();
        }
        catch (IOException ignored) {
            // the request is gone anyway
        }
    }
}
