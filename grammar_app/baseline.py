"""The baseline: LanguageTool, a rule-based checker that runs locally and needs Java 17+."""


class RuleBasedCorrector:
    def __init__(self):
        import language_tool_python  # imported here so the app still opens without Java

        self.tool = language_tool_python.LanguageTool("en-US")

    def correct(self, text: str) -> str:
        return self.tool.correct(text)

    def close(self) -> None:
        self.tool.close()
