use abacus::Abacus;
use serde_json::{Value, json};

use crate::{
    BoxFuture,
    tools::tool::{Tool, ToolOutput, ToolSchema},
};

/// Built-in calculator, unit converter, currency converter, and date evaluator
/// powered by [`Abacus`].
///
/// Holds a single reusable [`Abacus`] instance instead of re-initializing
/// unit/currency tables on every call.
pub struct CalculatorTool {
    schema: ToolSchema,
    abacus: Abacus,
    direct_response: bool,
}

impl CalculatorTool {
    /// Creates a new calculator tool that passes its evaluation result to the LLM.
    pub fn new() -> Self {
        let schema = ToolSchema::new(
            "calculator",
            "Calculator and unit conversion engine to evaluate mathematical expressions, arithmetic questions (e.g. 'what is 2+2'), physical units and conversions (e.g. 'two centimeters plus two meters', '100 km/h in mph'), currencies ($50 + €20 in USD), percentages/discounts, and relative dates.",
            json!({
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Mathematical, physical unit, currency, or date expression to evaluate"
                    }
                },
                "required": ["expression"]
            }),
        );

        Self {
            schema,
            abacus: Abacus::standard(),
            direct_response: false,
        }
    }

    /// Enables or disables Tier-0 direct responses (bypassing the LLM for instant replies).
    pub fn with_direct_response(mut self, direct: bool) -> Self {
        self.direct_response = direct;
        self
    }

    /// Evaluates a single expression directly against the cached [`Abacus`] engine.
    pub fn eval_expression(&self, expr: &str) -> Result<String, String> {
        let trimmed = expr.trim();
        if trimmed.is_empty() {
            return Err("empty expression".to_owned());
        }

        self.abacus
            .eval(trimmed)
            .map(|res| res.to_string())
            .map_err(|err| format!("eval error for '{trimmed}': {err}"))
    }
}

impl Default for CalculatorTool {
    fn default() -> Self {
        Self::new()
    }
}

impl Tool for CalculatorTool {
    fn id(&self) -> &str {
        "calculator"
    }

    fn schema(&self) -> &ToolSchema {
        &self.schema
    }

    fn execute(&self, args: Value) -> BoxFuture<'_, Result<ToolOutput, String>> {
        let raw_expr = args
            .get("expression")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();

        let result = self.eval_expression(&raw_expr).map(|val| {
            if self.direct_response {
                ToolOutput::Direct(val)
            } else {
                ToolOutput::Context(format!("eval result: {raw_expr} = {val}"))
            }
        });

        Box::pin(async move { result })
    }
}
