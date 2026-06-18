import * as fs from "fs";
import * as path from "path";
import { restartService } from ".";
import { isServiceRunning } from "./processCheck";

type RouterConfig = Record<string, string | number | undefined>;

interface ModelProfile {
  description?: string;
  Router?: RouterConfig;
  router?: RouterConfig;
  [key: string]: any;
}

interface Config {
  Router?: RouterConfig;
  ModelProfiles?: Record<string, ModelProfile | RouterConfig>;
  activeModelProfile?: string;
  [key: string]: any;
}

const ROUTER_KEYS = [
  "default",
  "background",
  "think",
  "longContext",
  "longContextThreshold",
  "webSearch",
  "image",
];

function getConfigPath(): string {
  const configDir = path.join(
    process.env.HOME || process.env.USERPROFILE || "",
    ".claude-code-router"
  );
  return path.join(configDir, "config.json");
}

function loadConfig(): Config {
  const configPath = getConfigPath();
  if (!fs.existsSync(configPath)) {
    throw new Error(`config.json not found at ${configPath}`);
  }
  return JSON.parse(fs.readFileSync(configPath, "utf-8"));
}

function saveConfig(config: Config): void {
  fs.writeFileSync(getConfigPath(), JSON.stringify(config, null, 2), "utf-8");
}

function getProfileRouter(profile: ModelProfile | RouterConfig): RouterConfig {
  const profileWithRouter = profile as ModelProfile;
  const router = profileWithRouter.Router || profileWithRouter.router;
  if (router) {
    return router;
  }

  const directRouter: RouterConfig = {};
  for (const key of ROUTER_KEYS) {
    if (profile[key] !== undefined) {
      directRouter[key] = profile[key] as string | number;
    }
  }
  return directRouter;
}

function printProfiles(config: Config): void {
  const profiles = config.ModelProfiles || {};
  const names = Object.keys(profiles);
  if (!names.length) {
    console.log("No ModelProfiles configured.");
    return;
  }

  console.log("Available model profiles:");
  for (const name of names) {
    const profile = profiles[name] as ModelProfile;
    const current = config.activeModelProfile === name ? " (active)" : "";
    const description = profile.description ? ` - ${profile.description}` : "";
    console.log(`  ${name}${current}${description}`);
  }
}

export async function runModelProfileSwitch(profileName?: string): Promise<void> {
  const config = loadConfig();
  const profiles = config.ModelProfiles || {};

  if (!profileName || profileName === "--list" || profileName === "list") {
    printProfiles(config);
    return;
  }

  const profile = profiles[profileName];
  if (!profile) {
    printProfiles(config);
    throw new Error(`Unknown model profile: ${profileName}`);
  }

  const router = getProfileRouter(profile);
  if (!Object.keys(router).length) {
    throw new Error(`Model profile "${profileName}" has no Router settings.`);
  }

  config.Router = {
    ...(config.Router || {}),
    ...router,
  };
  config.activeModelProfile = profileName;

  saveConfig(config);

  console.log(`Switched model profile to: ${profileName}`);
  for (const key of ROUTER_KEYS) {
    if (router[key] !== undefined) {
      console.log(`  ${key}: ${router[key]}`);
    }
  }

  if (isServiceRunning()) {
    console.log("Restarting Claude Code Router to apply the new profile...");
    await restartService();
  } else {
    console.log("Claude Code Router is not running. The profile will apply on next start.");
  }
}
