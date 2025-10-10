"""
Tests for GADS report generation system
"""

import pytest
import tempfile
import os
import json
from pathlib import Path
from unittest.mock import patch, MagicMock

from gads.eval.report import (
    EvaluationReportGenerator, generate_metrics_summary, 
    generate_evaluation_report
)


class TestEvaluationReportGenerator:
    """Test cases for EvaluationReportGenerator class"""
    
    def test_generator_initialization(self):
        """Test report generator initialization"""
        generator = EvaluationReportGenerator()
        assert generator.template_dir is None
        
        generator_with_template = EvaluationReportGenerator("/path/to/templates")
        assert generator_with_template.template_dir == Path("/path/to/templates")
    
    def test_get_quality_class(self):
        """Test quality class determination"""
        generator = EvaluationReportGenerator()
        
        assert generator._get_quality_class(0.95) == "good"
        assert generator._get_quality_class(0.85) == "good"
        assert generator._get_quality_class(0.75) == "warning"
        assert generator._get_quality_class(0.65) == "warning"
        assert generator._get_quality_class(0.45) == "poor"
        assert generator._get_quality_class(0.25) == "poor"
    
    def test_generate_summary_cards(self):
        """Test summary cards generation"""
        generator = EvaluationReportGenerator()
        
        overall = {
            'precision': 0.85,
            'recall': 0.80,
            'f1_score': 0.82
        }
        temporal = {
            'mean_detection_latency': 0.15
        }
        summary = {}
        
        cards_html = generator._generate_summary_cards(overall, temporal, summary)
        
        assert '85.0' in cards_html  # Precision percentage
        assert '80.0' in cards_html  # Recall percentage
        assert '82.0' in cards_html  # F1 percentage
        assert '150' in cards_html   # Latency in ms
        assert 'card precision' in cards_html
        assert 'card recall' in cards_html
        assert 'card f1' in cards_html
        assert 'card latency' in cards_html
    
    def test_generate_overall_metrics_table(self):
        """Test overall metrics table generation"""
        generator = EvaluationReportGenerator()
        
        overall = {
            'precision': 0.85,
            'recall': 0.80,
            'f1_score': 0.82,
            'true_positives': 17,
            'false_positives': 3,
            'false_negatives': 4,
            'support': 21
        }
        
        table_html = generator._generate_overall_metrics_table(overall)
        
        assert 'Precision' in table_html
        assert 'Recall' in table_html
        assert 'F1 Score' in table_html
        assert '0.850' in table_html
        assert '0.800' in table_html
        assert '0.820' in table_html
        assert 'TP: 17, FP: 3' in table_html
        assert 'TP: 17, FN: 4' in table_html
        assert 'Support: 21' in table_html
        assert 'good' in table_html  # Quality classes
    
    def test_generate_temporal_metrics_table(self):
        """Test temporal metrics table generation"""
        generator = EvaluationReportGenerator()
        
        temporal = {
            'mean_detection_latency': 0.125,
            'median_detection_latency': 0.100,
            'latency_std': 0.050,
            'mean_temporal_iou': 0.85,
            'temporal_precision_200ms': 0.90,
            'temporal_precision_500ms': 0.95,
            'transient_recall': 0.88
        }
        
        table_html = generator._generate_temporal_metrics_table(temporal)
        
        assert 'Mean Detection Latency' in table_html
        assert '125.0 ms' in table_html
        assert '100.0 ms' in table_html
        assert '50.0 ms' in table_html
        assert '0.850' in table_html
        assert '0.900' in table_html
        assert '0.950' in table_html
        assert '0.880' in table_html
        assert 'Average time from event start' in table_html
    
    def test_generate_per_class_table(self):
        """Test per-class metrics table generation"""
        generator = EvaluationReportGenerator()
        
        per_class = {
            'SYS_BLACK': {
                'precision': 0.90,
                'recall': 0.85,
                'f1_score': 0.87,
                'support': 10
            },
            'PERF_FREEZE': {
                'precision': 0.75,
                'recall': 0.80,
                'f1_score': 0.77,
                'support': 8
            }
        }
        
        table_html = generator._generate_per_class_table(per_class)
        
        assert 'SYS_BLACK' in table_html
        assert 'PERF_FREEZE' in table_html
        assert '0.900' in table_html
        assert '0.850' in table_html
        assert '0.870' in table_html
        assert '0.750' in table_html
        assert '0.800' in table_html
        assert '0.770' in table_html
        assert 'good' in table_html
        assert 'warning' in table_html
    
    def test_generate_per_class_table_empty(self):
        """Test per-class table with no data"""
        generator = EvaluationReportGenerator()
        
        table_html = generator._generate_per_class_table({})
        
        assert 'No per-class metrics available' in table_html
    
    def test_generate_confusion_matrix_table(self):
        """Test confusion matrix table generation"""
        generator = EvaluationReportGenerator()
        
        confusion_matrix = {
            'SYS_BLACK': {
                'SYS_BLACK': 8,
                'SYS_WHITE': 1,
                'MISSED': 1
            },
            'PERF_FREEZE': {
                'PERF_FREEZE': 6,
                'SYS_BLACK': 1,
                'MISSED': 2
            },
            'FALSE_POSITIVE': {
                'SYS_WHITE': 2,
                'VIS_SCREEN_TEAR': 1
            }
        }
        
        table_html = generator._generate_confusion_matrix_table(confusion_matrix)
        
        assert 'SYS_BLACK' in table_html
        assert 'PERF_FREEZE' in table_html
        assert 'FALSE_POSITIVE' in table_html
        assert 'MISSED' in table_html
        assert 'diagonal' in table_html  # Correct classifications
        assert 'off-diagonal' in table_html  # Incorrect classifications
        assert '8' in table_html  # Correct SYS_BLACK count
        assert '6' in table_html  # Correct PERF_FREEZE count
    
    def test_generate_confusion_matrix_table_empty(self):
        """Test confusion matrix table with no data"""
        generator = EvaluationReportGenerator()
        
        table_html = generator._generate_confusion_matrix_table({})
        
        assert 'No confusion matrix available' in table_html
    
    def test_generate_event_summary(self):
        """Test event summary generation"""
        generator = EvaluationReportGenerator()
        
        summary = {
            'total_ground_truth_events': 25,
            'total_detection_events': 28,
            'total_matches': 20,
            'unmatched_ground_truth': 5,
            'unmatched_detections': 8
        }
        
        table_html = generator._generate_event_summary(summary)
        
        assert 'Total Ground Truth Events' in table_html
        assert 'Total Detection Events' in table_html
        assert 'Matched Events' in table_html
        assert 'Unmatched Ground Truth' in table_html
        assert 'Unmatched Detections' in table_html
        assert '25' in table_html
        assert '28' in table_html
        assert '20' in table_html
        assert '5' in table_html
        assert '8' in table_html
    
    def test_generate_config_table(self):
        """Test configuration table generation"""
        generator = EvaluationReportGenerator()
        
        config = {
            'temporal_tolerance': 0.5,
            'min_temporal_iou': 0.1,
            'confidence_threshold': 0.6,
            'strict_type_matching': True
        }
        
        table_html = generator._generate_config_table(config)
        
        assert 'Temporal Tolerance' in table_html
        assert 'Min Temporal Iou' in table_html
        assert 'Confidence Threshold' in table_html
        assert 'Strict Type Matching' in table_html
        assert '0.5' in table_html
        assert '0.1' in table_html
        assert '0.6' in table_html
        assert 'True' in table_html
    
    def test_generate_config_table_empty(self):
        """Test configuration table with no data"""
        generator = EvaluationReportGenerator()
        
        table_html = generator._generate_config_table({})
        
        assert 'No configuration information available' in table_html
    
    def test_generate_html_report(self):
        """Test complete HTML report generation"""
        generator = EvaluationReportGenerator()
        
        results_dict = {
            'overall_metrics': {
                'precision': 0.85,
                'recall': 0.80,
                'f1_score': 0.82,
                'true_positives': 17,
                'false_positives': 3,
                'false_negatives': 4,
                'support': 21
            },
            'temporal_metrics': {
                'mean_detection_latency': 0.125,
                'temporal_precision_200ms': 0.90
            },
            'per_class_metrics': {
                'SYS_BLACK': {
                    'precision': 0.90,
                    'recall': 0.85,
                    'f1_score': 0.87,
                    'support': 10
                }
            },
            'confusion_matrix': {
                'SYS_BLACK': {
                    'SYS_BLACK': 8,
                    'MISSED': 2
                }
            },
            'summary': {
                'total_ground_truth_events': 21,
                'total_detection_events': 20,
                'total_matches': 17
            },
            'evaluation_config': {
                'temporal_tolerance': 0.5,
                'confidence_threshold': 0.6
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.html', delete=False) as f:
            temp_path = f.name
        
        try:
            output_path = generator.generate_html_report(
                results_dict, temp_path, "Test Report"
            )
            
            assert output_path == temp_path
            assert os.path.exists(temp_path)
            
            # Read and check content
            with open(temp_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            assert '<!DOCTYPE html>' in content
            assert 'Test Report' in content
            assert 'Overall Performance' in content
            assert 'Temporal Metrics' in content
            assert 'Per-Class Performance' in content
            assert 'Confusion Matrix' in content
            assert 'Event Summary' in content
            assert 'Configuration' in content
            assert '85.0' in content  # Precision percentage
            assert 'SYS_BLACK' in content
            
        finally:
            os.unlink(temp_path)


class TestMetricsSummary:
    """Test cases for metrics summary generation"""
    
    def test_generate_metrics_summary(self):
        """Test metrics summary generation"""
        results_dict = {
            'overall_metrics': {
                'precision': 0.92,
                'recall': 0.85,
                'f1_score': 0.88
            },
            'temporal_metrics': {
                'mean_detection_latency': 0.150,
                'temporal_precision_200ms': 0.90,
                'transient_recall': 0.88
            },
            'summary': {
                'total_ground_truth_events': 25,
                'total_detection_events': 28,
                'total_matches': 21,
                'unmatched_detections': 7,
                'unmatched_ground_truth': 4
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            generate_metrics_summary(results_dict, temp_path)
            
            assert os.path.exists(temp_path)
            
            # Load and check content
            with open(temp_path, 'r') as f:
                summary = json.load(f)
            
            assert 'timestamp' in summary
            assert 'overall_performance' in summary
            assert 'temporal_performance' in summary
            assert 'event_counts' in summary
            assert 'mvp_criteria' in summary
            
            # Check overall performance
            overall = summary['overall_performance']
            assert overall['precision'] == 0.92
            assert overall['recall'] == 0.85
            assert overall['f1_score'] == 0.88
            assert overall['meets_mvp_precision'] == True  # >= 0.9
            assert overall['meets_mvp_recall'] == True   # >= 0.8
            
            # Check temporal performance
            temporal = summary['temporal_performance']
            assert temporal['mean_latency_ms'] == 150.0
            assert temporal['temporal_precision_200ms'] == 0.90
            assert temporal['transient_recall'] == 0.88
            assert temporal['meets_latency_target'] == True  # <= 200ms
            
            # Check event counts
            events = summary['event_counts']
            assert events['total_ground_truth'] == 25
            assert events['total_detections'] == 28
            assert events['matches'] == 21
            assert events['false_positives'] == 7
            assert events['false_negatives'] == 4
            
            # Check MVP criteria
            mvp = summary['mvp_criteria']
            assert mvp['precision_target'] == 0.9
            assert mvp['recall_target'] == 0.8
            assert mvp['latency_target_ms'] == 200
            assert mvp['meets_all_targets'] == True
            
        finally:
            os.unlink(temp_path)
    
    def test_generate_metrics_summary_failing_mvp(self):
        """Test metrics summary with failing MVP criteria"""
        results_dict = {
            'overall_metrics': {
                'precision': 0.75,  # Below 0.9 target
                'recall': 0.70,     # Below 0.8 target
                'f1_score': 0.72
            },
            'temporal_metrics': {
                'mean_detection_latency': 0.250,  # Above 200ms target
                'temporal_precision_200ms': 0.60,
                'transient_recall': 0.65
            },
            'summary': {
                'total_ground_truth_events': 20,
                'total_detection_events': 25,
                'total_matches': 14,
                'unmatched_detections': 11,
                'unmatched_ground_truth': 6
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            generate_metrics_summary(results_dict, temp_path)
            
            with open(temp_path, 'r') as f:
                summary = json.load(f)
            
            # Check that MVP criteria are not met
            overall = summary['overall_performance']
            assert overall['meets_mvp_precision'] == False
            assert overall['meets_mvp_recall'] == False
            
            temporal = summary['temporal_performance']
            assert temporal['meets_latency_target'] == False
            
            mvp = summary['mvp_criteria']
            assert mvp['meets_all_targets'] == False
            
        finally:
            os.unlink(temp_path)


class TestGenerateEvaluationReport:
    """Test cases for complete evaluation report generation"""
    
    def test_generate_evaluation_report(self):
        """Test complete evaluation report generation"""
        # Create test results file
        test_results = {
            'overall_metrics': {
                'precision': 0.88,
                'recall': 0.82,
                'f1_score': 0.85,
                'true_positives': 18,
                'false_positives': 2,
                'false_negatives': 4,
                'support': 22
            },
            'temporal_metrics': {
                'mean_detection_latency': 0.125,
                'temporal_precision_200ms': 0.95
            },
            'per_class_metrics': {
                'SYS_BLACK': {
                    'precision': 0.90,
                    'recall': 0.85,
                    'f1_score': 0.87,
                    'support': 12
                }
            },
            'summary': {
                'total_ground_truth_events': 22,
                'total_detection_events': 20,
                'total_matches': 18
            },
            'evaluation_config': {
                'temporal_tolerance': 0.5
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(test_results, f)
            results_file = f.name
        
        with tempfile.TemporaryDirectory() as output_dir:
            try:
                generated_files = generate_evaluation_report(
                    results_file, output_dir, "Test Evaluation Report"
                )
                
                # Check that all expected files were generated
                assert 'html_report' in generated_files
                assert 'metrics_summary' in generated_files
                assert 'evaluation_results' in generated_files
                
                # Check that files exist
                assert os.path.exists(generated_files['html_report'])
                assert os.path.exists(generated_files['metrics_summary'])
                assert os.path.exists(generated_files['evaluation_results'])
                
                # Check HTML report content
                with open(generated_files['html_report'], 'r', encoding='utf-8') as f:
                    html_content = f.read()
                
                assert 'Test Evaluation Report' in html_content
                assert '88.0' in html_content  # Precision percentage
                assert 'SYS_BLACK' in html_content
                
                # Check metrics summary content
                with open(generated_files['metrics_summary'], 'r') as f:
                    summary = json.load(f)
                
                assert summary['overall_performance']['precision'] == 0.88
                assert summary['overall_performance']['meets_mvp_precision'] == False  # < 0.9
                assert summary['overall_performance']['meets_mvp_recall'] == True   # >= 0.8
                
                # Check that results were copied
                with open(generated_files['evaluation_results'], 'r') as f:
                    copied_results = json.load(f)
                
                assert copied_results['overall_metrics']['precision'] == 0.88
                
            finally:
                os.unlink(results_file)


if __name__ == "__main__":
    pytest.main([__file__])