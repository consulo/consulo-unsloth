import org.jspecify.annotations.NullMarked;

/**
 * @author VISTALL
 * @since 2026-12-12
 */
@NullMarked
module consulo.unsloth {
    requires consulo.ai.api;
    requires consulo.ui.api;
    requires java.net.http;
    requires com.google.gson;
}
