import { render } from "@solidjs/web";
import "soulwindow/css";
import "soulwindow/css/pro/daw.css";
import "bootstrap-icons/font/bootstrap-icons.css";
import "./app.css";
import "./theme";
import { App } from "./App";
import { loadSettingsFile } from "./settingsFile";

// The settings come from a file through Rust: read them before the first render so no control starts on a default.
void loadSettingsFile().then((saved) => render(() => <App saved={saved} />, document.getElementById("app")!));
