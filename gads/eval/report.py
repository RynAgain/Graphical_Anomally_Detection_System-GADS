"""
GADS Report Generation System

This module generates comprehensive HTML reports and metrics summaries
from evaluation results, including visualizations and detailed analysis.
"""

import json
import os
from typing import Dict, List, Any, Optional
from pathlib import Path
import logging
from datetime import datetime

from gads.eval.scorer import EvaluationResults, load_evaluation_results


logger = logging.getLogger(__name__)


class EvaluationReportGenerator:
    """
    Generates comprehensive HTML reports from evaluation results.
    """
    
    def __init__(self, template_dir: Optional[str] = None):
        """
        Initialize report generator.
        
        Args:
            template_dir: Directory containing HTML templates (optional)
        """
        self.template_dir = Path(template_dir) if template_dir else None
        
    def generate_html_report(self, 
                           results_dict: Dict[str, Any],
                           output_file: str,
                           title: str = "GADS Evaluation Report") -> str:
        """
        Generate comprehensive HTML report from evaluation results.
        
        Args:
            results_dict: Evaluation results dictionary
            output_file: Path to output HTML file
            title: Report title
            
        Returns:
            Path to generated HTML file
        """
        logger.info(f"Generating HTML report: {output_file}")
        
        # Generate HTML content
        html_content = self._generate_html_content(results_dict, title)
        
        # Write to file
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        logger.info(f"HTML report generated: {output_file}")
        return output_file
    
    def _generate_html_content(self, results: Dict[str, Any], title: str) -> str:
        """Generate complete HTML content for the report"""
        
        # Extract key metrics
        overall = results.get('overall_metrics', {})
        temporal = results.get('temporal_metrics', {})
        summary = results.get('summary', {})
        per_class = results.get('per_class_metrics', {})
        confusion_matrix = results.get('confusion_matrix', {})
        
        html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        {self._get_css_styles()}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>{title}</h1>
            <p class="timestamp">Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </header>
        
        <div class="summary-cards">
            {self._generate_summary_cards(overall, temporal, summary)}
        </div>
        
        <div class="metrics-section">
            <h2>Overall Performance</h2>
            {self._generate_overall_metrics_table(overall)}
        </div>
        
        <div class="metrics-section">
            <h2>Temporal Metrics</h2>
            {self._generate_temporal_metrics_table(temporal)}
        </div>
        
        <div class="metrics-section">
            <h2>Per-Class Performance</h2>
            {self._generate_per_class_table(per_class)}
        </div>
        
        <div class="metrics-section">
            <h2>Confusion Matrix</h2>
            {self._generate_confusion_matrix_table(confusion_matrix)}
        </div>
        
        <div class="metrics-section">
            <h2>Event Summary</h2>
            {self._generate_event_summary(summary)}
        </div>
        
        <div class="metrics-section">
            <h2>Configuration</h2>
            {self._generate_config_table(results.get('evaluation_config', {}))}
        </div>
    </div>
</body>
</html>
"""
        return html
    
    def _get_css_styles(self) -> str:
        """Get CSS styles for the HTML report"""
        return """
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            line-height: 1.6;
            color: #333;
            background-color: #f5f5f5;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }
        
        header {
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            margin-bottom: 30px;
            text-align: center;
        }
        
        header h1 {
            color: #2c3e50;
            margin-bottom: 10px;
        }
        
        .timestamp {
            color: #7f8c8d;
            font-size: 0.9em;
        }
        
        .summary-cards {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        
        .card {
            background: white;
            padding: 20px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            text-align: center;
        }
        
        .card h3 {
            color: #34495e;
            margin-bottom: 10px;
            font-size: 0.9em;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        .card .value {
            font-size: 2em;
            font-weight: bold;
            margin-bottom: 5px;
        }
        
        .card .unit {
            color: #7f8c8d;
            font-size: 0.8em;
        }
        
        .card.precision .value { color: #3498db; }
        .card.recall .value { color: #e74c3c; }
        .card.f1 .value { color: #2ecc71; }
        .card.latency .value { color: #f39c12; }
        
        .metrics-section {
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            margin-bottom: 30px;
        }
        
        .metrics-section h2 {
            color: #2c3e50;
            margin-bottom: 20px;
            border-bottom: 2px solid #ecf0f1;
            padding-bottom: 10px;
        }
        
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }
        
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ecf0f1;
        }
        
        th {
            background-color: #f8f9fa;
            font-weight: 600;
            color: #2c3e50;
        }
        
        tr:hover {
            background-color: #f8f9fa;
        }
        
        .metric-value {
            font-weight: 600;
        }
        
        .good { color: #27ae60; }
        .warning { color: #f39c12; }
        .poor { color: #e74c3c; }
        
        .confusion-matrix {
            overflow-x: auto;
        }
        
        .confusion-matrix table {
            min-width: 600px;
        }
        
        .confusion-matrix th,
        .confusion-matrix td {
            text-align: center;
            min-width: 80px;
        }
        
        .confusion-cell {
            font-weight: bold;
        }
        
        .confusion-cell.diagonal {
            background-color: #d5f4e6;
            color: #27ae60;
        }
        
        .confusion-cell.off-diagonal {
            background-color: #fadbd8;
            color: #e74c3c;
        }
        
        .config-table {
            background-color: #f8f9fa;
        }
        
        .config-table td:first-child {
            font-weight: 600;
            color: #2c3e50;
        }
        """
    
    def _generate_summary_cards(self, overall: Dict, temporal: Dict, summary: Dict) -> str:
        """Generate summary cards HTML"""
        precision = overall.get('precision', 0) * 100
        recall = overall.get('recall', 0) * 100
        f1 = overall.get('f1_score', 0) * 100
        latency = temporal.get('mean_detection_latency', 0) * 1000
        
        return f"""
        <div class="card precision">
            <h3>Precision</h3>
            <div class="value">{precision:.1f}</div>
            <div class="unit">%</div>
        </div>
        <div class="card recall">
            <h3>Recall</h3>
            <div class="value">{recall:.1f}</div>
            <div class="unit">%</div>
        </div>
        <div class="card f1">
            <h3>F1 Score</h3>
            <div class="value">{f1:.1f}</div>
            <div class="unit">%</div>
        </div>
        <div class="card latency">
            <h3>Avg Latency</h3>
            <div class="value">{latency:.0f}</div>
            <div class="unit">ms</div>
        </div>
        """
    
    def _generate_overall_metrics_table(self, overall: Dict) -> str:
        """Generate overall metrics table HTML"""
        precision = overall.get('precision', 0)
        recall = overall.get('recall', 0)
        f1 = overall.get('f1_score', 0)
        
        # Determine quality classes
        precision_class = self._get_quality_class(precision)
        recall_class = self._get_quality_class(recall)
        f1_class = self._get_quality_class(f1)
        
        return f"""
        <table>
            <thead>
                <tr>
                    <th>Metric</th>
                    <th>Value</th>
                    <th>Count</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>Precision</td>
                    <td class="metric-value {precision_class}">{precision:.3f}</td>
                    <td>TP: {overall.get('true_positives', 0)}, FP: {overall.get('false_positives', 0)}</td>
                </tr>
                <tr>
                    <td>Recall</td>
                    <td class="metric-value {recall_class}">{recall:.3f}</td>
                    <td>TP: {overall.get('true_positives', 0)}, FN: {overall.get('false_negatives', 0)}</td>
                </tr>
                <tr>
                    <td>F1 Score</td>
                    <td class="metric-value {f1_class}">{f1:.3f}</td>
                    <td>Support: {overall.get('support', 0)}</td>
                </tr>
            </tbody>
        </table>
        """
    
    def _generate_temporal_metrics_table(self, temporal: Dict) -> str:
        """Generate temporal metrics table HTML"""
        mean_latency = temporal.get('mean_detection_latency', 0) * 1000
        median_latency = temporal.get('median_detection_latency', 0) * 1000
        latency_std = temporal.get('latency_std', 0) * 1000
        
        return f"""
        <table>
            <thead>
                <tr>
                    <th>Metric</th>
                    <th>Value</th>
                    <th>Description</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>Mean Detection Latency</td>
                    <td class="metric-value">{mean_latency:.1f} ms</td>
                    <td>Average time from event start to detection</td>
                </tr>
                <tr>
                    <td>Median Detection Latency</td>
                    <td class="metric-value">{median_latency:.1f} ms</td>
                    <td>Median detection latency</td>
                </tr>
                <tr>
                    <td>Latency Std Dev</td>
                    <td class="metric-value">{latency_std:.1f} ms</td>
                    <td>Standard deviation of detection latencies</td>
                </tr>
                <tr>
                    <td>Mean Temporal IoU</td>
                    <td class="metric-value">{temporal.get('mean_temporal_iou', 0):.3f}</td>
                    <td>Average temporal overlap score</td>
                </tr>
                <tr>
                    <td>Temporal Precision (±200ms)</td>
                    <td class="metric-value">{temporal.get('temporal_precision_200ms', 0):.3f}</td>
                    <td>Fraction of detections within ±200ms</td>
                </tr>
                <tr>
                    <td>Temporal Precision (±500ms)</td>
                    <td class="metric-value">{temporal.get('temporal_precision_500ms', 0):.3f}</td>
                    <td>Fraction of detections within ±500ms</td>
                </tr>
                <tr>
                    <td>Transient Event Recall</td>
                    <td class="metric-value">{temporal.get('transient_recall', 0):.3f}</td>
                    <td>Recall for events ≤500ms duration</td>
                </tr>
            </tbody>
        </table>
        """
    
    def _generate_per_class_table(self, per_class: Dict) -> str:
        """Generate per-class metrics table HTML"""
        if not per_class:
            return "<p>No per-class metrics available.</p>"
        
        rows = []
        for anomaly_type, metrics in per_class.items():
            precision = metrics.get('precision', 0)
            recall = metrics.get('recall', 0)
            f1 = metrics.get('f1_score', 0)
            support = metrics.get('support', 0)
            
            precision_class = self._get_quality_class(precision)
            recall_class = self._get_quality_class(recall)
            f1_class = self._get_quality_class(f1)
            
            rows.append(f"""
                <tr>
                    <td><strong>{anomaly_type}</strong></td>
                    <td class="metric-value {precision_class}">{precision:.3f}</td>
                    <td class="metric-value {recall_class}">{recall:.3f}</td>
                    <td class="metric-value {f1_class}">{f1:.3f}</td>
                    <td>{support}</td>
                </tr>
            """)
        
        return f"""
        <table>
            <thead>
                <tr>
                    <th>Anomaly Type</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1 Score</th>
                    <th>Support</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
        """
    
    def _generate_confusion_matrix_table(self, confusion_matrix: Dict) -> str:
        """Generate confusion matrix table HTML"""
        if not confusion_matrix:
            return "<p>No confusion matrix available.</p>"
        
        # Get all unique labels
        all_labels = set()
        for gt_label, predictions in confusion_matrix.items():
            all_labels.add(gt_label)
            for pred_label in predictions.keys():
                all_labels.add(pred_label)
        
        # Remove special labels for cleaner display
        regular_labels = sorted([label for label in all_labels 
                               if label not in ['MISSED', 'FALSE_POSITIVE']])
        
        # Generate header
        header = "<tr><th>Ground Truth \\ Predicted</th>"
        for label in regular_labels:
            header += f"<th>{label}</th>"
        header += "<th>MISSED</th></tr>"
        
        # Generate rows
        rows = []
        for gt_label in regular_labels:
            if gt_label in confusion_matrix:
                row = f"<tr><td><strong>{gt_label}</strong></td>"
                for pred_label in regular_labels:
                    count = confusion_matrix[gt_label].get(pred_label, 0)
                    cell_class = "diagonal" if gt_label == pred_label else "off-diagonal"
                    row += f'<td class="confusion-cell {cell_class}">{count}</td>'
                
                # Add missed column
                missed = confusion_matrix[gt_label].get('MISSED', 0)
                row += f'<td class="confusion-cell off-diagonal">{missed}</td>'
                row += "</tr>"
                rows.append(row)
        
        # Add false positive row
        if 'FALSE_POSITIVE' in confusion_matrix:
            fp_row = "<tr><td><strong>FALSE_POSITIVE</strong></td>"
            for pred_label in regular_labels:
                count = confusion_matrix['FALSE_POSITIVE'].get(pred_label, 0)
                fp_row += f'<td class="confusion-cell off-diagonal">{count}</td>'
            fp_row += "<td>-</td></tr>"
            rows.append(fp_row)
        
        return f"""
        <div class="confusion-matrix">
            <table>
                <thead>
                    {header}
                </thead>
                <tbody>
                    {''.join(rows)}
                </tbody>
            </table>
        </div>
        """
    
    def _generate_event_summary(self, summary: Dict) -> str:
        """Generate event summary table HTML"""
        return f"""
        <table>
            <thead>
                <tr>
                    <th>Metric</th>
                    <th>Count</th>
                    <th>Description</th>
                </tr>
            </thead>
            <tbody>
                <tr>
                    <td>Total Ground Truth Events</td>
                    <td class="metric-value">{summary.get('total_ground_truth_events', 0)}</td>
                    <td>Number of events in ground truth</td>
                </tr>
                <tr>
                    <td>Total Detection Events</td>
                    <td class="metric-value">{summary.get('total_detection_events', 0)}</td>
                    <td>Number of detection events generated</td>
                </tr>
                <tr>
                    <td>Matched Events</td>
                    <td class="metric-value">{summary.get('total_matches', 0)}</td>
                    <td>Successfully matched GT-detection pairs</td>
                </tr>
                <tr>
                    <td>Unmatched Ground Truth</td>
                    <td class="metric-value">{summary.get('unmatched_ground_truth', 0)}</td>
                    <td>Ground truth events without matching detection</td>
                </tr>
                <tr>
                    <td>Unmatched Detections</td>
                    <td class="metric-value">{summary.get('unmatched_detections', 0)}</td>
                    <td>Detection events without matching ground truth</td>
                </tr>
            </tbody>
        </table>
        """
    
    def _generate_config_table(self, config: Dict) -> str:
        """Generate configuration table HTML"""
        if not config:
            return "<p>No configuration information available.</p>"
        
        rows = []
        for key, value in config.items():
            rows.append(f"""
                <tr>
                    <td>{key.replace('_', ' ').title()}</td>
                    <td>{value}</td>
                </tr>
            """)
        
        return f"""
        <table class="config-table">
            <thead>
                <tr>
                    <th>Parameter</th>
                    <th>Value</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows)}
            </tbody>
        </table>
        """
    
    def _get_quality_class(self, value: float) -> str:
        """Get CSS class based on metric quality"""
        if value >= 0.8:
            return "good"
        elif value >= 0.6:
            return "warning"
        else:
            return "poor"


def generate_metrics_summary(results_dict: Dict[str, Any], output_file: str):
    """
    Generate a concise metrics summary in JSON format.
    
    Args:
        results_dict: Evaluation results dictionary
        output_file: Path to output JSON file
    """
    overall = results_dict.get('overall_metrics', {})
    temporal = results_dict.get('temporal_metrics', {})
    summary = results_dict.get('summary', {})
    
    # Create summary
    metrics_summary = {
        'timestamp': datetime.now().isoformat(),
        'overall_performance': {
            'precision': overall.get('precision', 0),
            'recall': overall.get('recall', 0),
            'f1_score': overall.get('f1_score', 0),
            'meets_mvp_precision': overall.get('precision', 0) >= 0.9,
            'meets_mvp_recall': overall.get('recall', 0) >= 0.8
        },
        'temporal_performance': {
            'mean_latency_ms': temporal.get('mean_detection_latency', 0) * 1000,
            'temporal_precision_200ms': temporal.get('temporal_precision_200ms', 0),
            'transient_recall': temporal.get('transient_recall', 0),
            'meets_latency_target': temporal.get('mean_detection_latency', 0) * 1000 <= 200
        },
        'event_counts': {
            'total_ground_truth': summary.get('total_ground_truth_events', 0),
            'total_detections': summary.get('total_detection_events', 0),
            'matches': summary.get('total_matches', 0),
            'false_positives': summary.get('unmatched_detections', 0),
            'false_negatives': summary.get('unmatched_ground_truth', 0)
        },
        'mvp_criteria': {
            'precision_target': 0.9,
            'recall_target': 0.8,
            'latency_target_ms': 200,
            'meets_all_targets': (
                overall.get('precision', 0) >= 0.9 and
                overall.get('recall', 0) >= 0.8 and
                temporal.get('mean_detection_latency', 0) * 1000 <= 200
            )
        }
    }
    
    # Save summary
    with open(output_file, 'w') as f:
        json.dump(metrics_summary, f, indent=2)
    
    logger.info(f"Metrics summary saved to {output_file}")


def generate_evaluation_report(results_file: str, 
                             output_dir: str,
                             title: str = "GADS Evaluation Report") -> Dict[str, str]:
    """
    Generate complete evaluation report including HTML and summary.
    
    Args:
        results_file: Path to evaluation results JSON file
        output_dir: Directory for output files
        title: Report title
        
    Returns:
        Dictionary with paths to generated files
    """
    # Load results
    results = load_evaluation_results(results_file)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate HTML report
    report_generator = EvaluationReportGenerator()
    html_file = os.path.join(output_dir, 'evaluation_report.html')
    report_generator.generate_html_report(results, html_file, title)
    
    # Generate metrics summary
    summary_file = os.path.join(output_dir, 'metrics_summary.json')
    generate_metrics_summary(results, summary_file)
    
    # Copy original results file to output directory
    results_copy = os.path.join(output_dir, 'evaluation_results.json')
    with open(results_file, 'r') as src, open(results_copy, 'w') as dst:
        dst.write(src.read())
    
    generated_files = {
        'html_report': html_file,
        'metrics_summary': summary_file,
        'evaluation_results': results_copy
    }
    
    logger.info(f"Complete evaluation report generated in {output_dir}")
    return generated_files