from __future__ import annotations

from agent_evals.domain.models import ToolDefinition

TABLE_DESCRIPTION = """Available table: sales
Columns:
- Store_Number (INTEGER): store identifier
- SKU_Coded (INTEGER): product SKU identifier
- Sold_Date (DATE): transaction date
- Qty_Sold (INTEGER): units sold
- Total_Sale_Value (DOUBLE): sale value in dollars
- On_Promo (INTEGER): 1 when the item was on promotion, else 0"""


def tool_definitions(tool_descriptions: dict[str, str]) -> list[ToolDefinition]:
    return [
        ToolDefinition(
            name="lookup_sales_data",
            description=tool_descriptions["lookup_sales_data"],
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "A natural-language request for sales data",
                    }
                },
                "required": ["prompt"],
                "additionalProperties": False,
            },
        ),
        ToolDefinition(
            name="analyze_sales_data",
            description=tool_descriptions["analyze_sales_data"],
            parameters={
                "type": "object",
                "properties": {
                    "data": {
                        "type": "string",
                        "description": "The tabular sales data to analyze",
                    },
                    "prompt": {
                        "type": "string",
                        "description": "The analysis question to answer",
                    },
                },
                "required": ["data", "prompt"],
                "additionalProperties": False,
            },
        ),
        ToolDefinition(
            name="generate_visualization",
            description=tool_descriptions["generate_visualization"],
            parameters={
                "type": "object",
                "properties": {
                    "data": {
                        "type": "string",
                        "description": "The tabular sales data to visualize",
                    },
                    "visualization_goal": {
                        "type": "string",
                        "description": "What the visualization should show",
                    },
                },
                "required": ["data", "visualization_goal"],
                "additionalProperties": False,
            },
        ),
    ]


def sql_prompt(user_prompt: str, sql_generation_prompt: str, table_name: str) -> str:
    return (
        f"{sql_generation_prompt}\n\n"
        f"{TABLE_DESCRIPTION.replace('sales', table_name, 1)}\n\n"
        f"User prompt: {user_prompt}\nSQL:"
    )


def analysis_prompt(data: str, user_prompt: str) -> str:
    return (
        "Analyze the following sales data to answer the request. "
        "Respond with a concise text analysis only.\n\n"
        f"Data:\n{data}\n\nRequest: {user_prompt}"
    )


def visualization_config_prompt(data: str, visualization_goal: str) -> str:
    return (
        "Choose a chart configuration for the sales data. Return JSON with chart_type, "
        "x_axis, y_axis, and title. Use only column names that exist in the data.\n\n"
        f"Data:\n{data}\n\nVisualization goal: {visualization_goal}"
    )


def visualization_code_prompt(data: str, goal: str, config_json: str) -> str:
    return (
        "Generate standalone Python code using pandas and matplotlib that draws the requested "
        "chart from the data and chart configuration below. Embed the needed values directly "
        "in the code. Save the figure as chart.png and do not call plt.show(). "
        "Only return the code, no other text.\n\n"
        f"Visualization goal: {goal}\nChart configuration: {config_json}\n\nData:\n{data}"
    )
