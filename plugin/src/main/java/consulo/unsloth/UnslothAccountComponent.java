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

import consulo.disposer.Disposable;
import consulo.disposer.Disposer;
import consulo.localize.LocalizeValue;
import consulo.ui.Button;
import consulo.ui.Component;
import consulo.ui.Label;
import consulo.ui.TextBox;
import consulo.ui.UIAccess;
import consulo.ui.annotation.RequiredUIAccess;
import consulo.ui.layout.DockLayout;
import consulo.ui.layout.VerticalLayout;
import consulo.unsloth.localize.UnslothLocalize;

import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;
import java.util.concurrent.Executor;

/**
 * The Studio an account of Unsloth talks to, and a check whether it runs there. The key is not checked - the account
 * form keeps it to itself.
 *
 * @author VISTALL
 * @since 2026-12-12
 */
final class UnslothAccountComponent {
    private final UnslothClient myClient;
    private final Executor myExecutor;
    private final Map<String, String> myOptions;
    private final UIAccess myUIAccess;

    private final VerticalLayout myRoot = VerticalLayout.create();
    private final Label myStatus = Label.create(UnslothLocalize.statusUnknown());
    private final Button myTestButton;

    private boolean myDisposed;

    @RequiredUIAccess
    UnslothAccountComponent(UnslothClient client, Executor executor, Map<String, String> options, Disposable uiDisposable) {
        myClient = client;
        myExecutor = executor;
        myOptions = options;
        myUIAccess = UIAccess.current();

        TextBox url = TextBox.create(options.getOrDefault(UnslothClient.URL_OPTION, ""));
        url.setPlaceholder(LocalizeValue.of(UnslothClient.DEFAULT_URL));
        url.addValueListener(event -> {
            String value = event.getValue();
            if (value == null || value.isBlank()) {
                options.remove(UnslothClient.URL_OPTION);
            }
            else {
                options.put(UnslothClient.URL_OPTION, value.strip());
            }
        });
        myTestButton = Button.create(UnslothLocalize.buttonTestConnection(), event -> testConnection());
        myRoot.add(DockLayout.create().left(Label.create(UnslothLocalize.labelServerUrl())).center(url).right(myTestButton));
        // the status has a row of its own - an error says where it failed and needs the room
        myRoot.add(myStatus);

        Disposer.register(uiDisposable, () -> myDisposed = true);
    }

    Component getComponent() {
        return myRoot;
    }

    @RequiredUIAccess
    private void testConnection() {
        String serverUrl = UnslothClient.serverUrl(Map.copyOf(myOptions));
        myTestButton.setEnabled(false);
        myStatus.setText(UnslothLocalize.statusChecking());

        CompletableFuture.runAsync(() -> {
            try {
                myClient.health(serverUrl);
            }
            catch (Exception e) {
                throw new CompletionException(e);
            }
        }, myExecutor).whenCompleteAsync((ignored, error) -> {
            if (myDisposed) {
                return;
            }
            myTestButton.setEnabled(true);
            if (error == null) {
                myStatus.setText(UnslothLocalize.statusConnected(serverUrl));
            }
            else {
                Throwable cause = error instanceof CompletionException && error.getCause() != null ? error.getCause() : error;
                String message = cause.getMessage();
                myStatus.setText(UnslothLocalize.statusFailed(message != null ? message : String.valueOf(cause)));
            }
        }, myUIAccess);
    }
}
