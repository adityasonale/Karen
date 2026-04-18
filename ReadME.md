config.yaml
    ↓
AppContainer          ← owns ALL shared resources
    ↓
VirtualAssistant      ← owns the graph
    ↓
CLIInterface / DiscordBot / Future modes   ← just UI layers