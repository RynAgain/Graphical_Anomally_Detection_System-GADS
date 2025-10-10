"""
GADS Web UI Application

A Flask-based web interface for visualizing anomaly detection results,
timelines, screenshots, and evaluation metrics.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
import logging

from flask import Flask, render_template, request, jsonify, send_file, abort
from werkzeug.utils import secure_filename

from gads.gen.ground_truth import load_ground_truth_events
from gads.detect.event_logger import load_detection_events
from gads.eval.scorer import load_evaluation_results


logger = logging.getLogger(__name__)


class GADSWebApp:
    """
    GADS Web Application for visualizing detection results and metrics.
    """
    
    def __init__(self, data_dir: str = "./runs", template_dir: Optional[str] = None):
        """
        Initialize the web application.
        
        Args:
            data_dir: Directory containing run data (ground truth, detections, etc.)
            template_dir: Directory containing HTML templates (optional)
        """
        self.data_dir = Path(data_dir)
        self.app = Flask(__name__, 
                        template_folder=template_dir or self._get_default_template_dir())
        
        # Configure Flask
        self.app.config['SECRET_KEY'] = 'gads-web-ui-secret-key'
        self.app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
        
        # Setup routes
        self._setup_routes()
        
        logger.info(f"GADS Web App initialized with data_dir={data_dir}")
    
    def _get_default_template_dir(self) -> str:
        """Get default template directory"""
        return os.path.join(os.path.dirname(__file__), 'templates')
    
    def _setup_routes(self):
        """Setup Flask routes"""
        
        @self.app.route('/')
        def index():
            """Main dashboard page"""
            runs = self._get_available_runs()
            return render_template('index.html', runs=runs)
        
        @self.app.route('/api/runs')
        def api_runs():
            """API endpoint to get available runs"""
            runs = self._get_available_runs()
            return jsonify(runs)
        
        @self.app.route('/run/<run_id>')
        def view_run(run_id):
            """View specific run details"""
            run_data = self._get_run_data(run_id)
            if not run_data:
                abort(404)
            return render_template('run_detail.html', run=run_data)
        
        @self.app.route('/api/run/<run_id>/timeline')
        def api_run_timeline(run_id):
            """API endpoint to get run timeline data"""
            timeline_data = self._get_run_timeline(run_id)
            if not timeline_data:
                abort(404)
            return jsonify(timeline_data)
        
        @self.app.route('/api/run/<run_id>/metrics')
        def api_run_metrics(run_id):
            """API endpoint to get run evaluation metrics"""
            metrics = self._get_run_metrics(run_id)
            if not metrics:
                abort(404)
            return jsonify(metrics)
        
        @self.app.route('/api/run/<run_id>/events')
        def api_run_events(run_id):
            """API endpoint to get run events (GT + detections)"""
            events = self._get_run_events(run_id)
            if not events:
                abort(404)
            return jsonify(events)
        
        @self.app.route('/screenshot/<run_id>/<filename>')
        def serve_screenshot(run_id, filename):
            """Serve screenshot files"""
            screenshot_path = self._get_screenshot_path(run_id, filename)
            if not screenshot_path or not screenshot_path.exists():
                abort(404)
            return send_file(screenshot_path)
        
        @self.app.route('/compare')
        def compare_runs():
            """Compare multiple runs"""
            runs = self._get_available_runs()
            return render_template('compare.html', runs=runs)
        
        @self.app.route('/api/compare')
        def api_compare_runs():
            """API endpoint to compare multiple runs"""
            run_ids = request.args.getlist('runs')
            if not run_ids:
                return jsonify({'error': 'No runs specified'}), 400
            
            comparison_data = self._compare_runs(run_ids)
            return jsonify(comparison_data)
        
        @self.app.errorhandler(404)
        def not_found(error):
            return render_template('error.html', 
                                 error_code=404, 
                                 error_message="Page not found"), 404
        
        @self.app.errorhandler(500)
        def internal_error(error):
            return render_template('error.html',
                                 error_code=500,
                                 error_message="Internal server error"), 500
    
    def _get_available_runs(self) -> List[Dict[str, Any]]:
        """Get list of available runs with metadata"""
        runs = []
        
        if not self.data_dir.exists():
            return runs
        
        for run_dir in self.data_dir.iterdir():
            if not run_dir.is_dir():
                continue
            
            run_info = self._get_run_info(run_dir.name)
            if run_info:
                runs.append(run_info)
        
        # Sort by creation time (newest first)
        runs.sort(key=lambda x: x.get('created_at', ''), reverse=True)
        return runs
    
    def _get_run_info(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Get basic information about a run"""
        run_dir = self.data_dir / run_id
        if not run_dir.exists():
            return None
        
        run_info = {
            'id': run_id,
            'name': run_id,
            'created_at': '',
            'has_ground_truth': False,
            'has_detections': False,
            'has_evaluation': False,
            'has_screenshots': False,
            'event_count': 0,
            'detection_count': 0
        }
        
        # Check for ground truth file
        gt_file = run_dir / 'ground_truth.jsonl'
        if gt_file.exists():
            run_info['has_ground_truth'] = True
            run_info['created_at'] = datetime.fromtimestamp(gt_file.stat().st_mtime).isoformat()
            try:
                gt_events = load_ground_truth_events(str(gt_file))
                run_info['event_count'] = len(gt_events)
            except Exception as e:
                logger.warning(f"Error loading ground truth for {run_id}: {e}")
        
        # Check for detection file
        det_file = run_dir / 'detections.jsonl'
        if det_file.exists():
            run_info['has_detections'] = True
            try:
                det_events = load_detection_events(str(det_file))
                run_info['detection_count'] = len(det_events)
            except Exception as e:
                logger.warning(f"Error loading detections for {run_id}: {e}")
        
        # Check for evaluation results
        eval_file = run_dir / 'evaluation_results.json'
        if eval_file.exists():
            run_info['has_evaluation'] = True
        
        # Check for screenshots
        screenshot_dir = run_dir / 'screenshots'
        if screenshot_dir.exists() and any(screenshot_dir.iterdir()):
            run_info['has_screenshots'] = True
        
        return run_info
    
    def _get_run_data(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Get complete run data"""
        run_dir = self.data_dir / run_id
        if not run_dir.exists():
            return None
        
        run_data = self._get_run_info(run_id)
        if not run_data:
            return None
        
        # Add timeline and metrics data
        run_data['timeline'] = self._get_run_timeline(run_id)
        run_data['metrics'] = self._get_run_metrics(run_id)
        
        return run_data
    
    def _get_run_timeline(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Get timeline data for a run"""
        run_dir = self.data_dir / run_id
        if not run_dir.exists():
            return None
        
        timeline_data = {
            'ground_truth_events': [],
            'detection_events': [],
            'time_range': {'start': 0, 'end': 0},
            'anomaly_types': set()
        }
        
        # Load ground truth events
        gt_file = run_dir / 'ground_truth.jsonl'
        if gt_file.exists():
            try:
                gt_events = load_ground_truth_events(str(gt_file))
                for event in gt_events:
                    event_data = {
                        'timestamp': event.start_time,
                        'end_time': event.start_time + event.duration,
                        'duration': event.duration,
                        'type': event.anomaly_type,
                        'severity': event.severity,
                        'parameters': event.parameters,
                        'event_type': 'ground_truth'
                    }
                    timeline_data['ground_truth_events'].append(event_data)
                    timeline_data['anomaly_types'].add(event.anomaly_type)
            except Exception as e:
                logger.error(f"Error loading ground truth timeline for {run_id}: {e}")
        
        # Load detection events
        det_file = run_dir / 'detections.jsonl'
        if det_file.exists():
            try:
                det_events = load_detection_events(str(det_file))
                for event in det_events:
                    event_data = {
                        'timestamp': event.timestamp,
                        'type': event.anomaly_type,
                        'confidence': event.confidence,
                        'severity': event.severity,
                        'detector': event.detector_name,
                        'frame_idx': event.frame_idx,
                        'screenshot': event.screenshot_path,
                        'metadata': event.metadata,
                        'event_type': 'detection'
                    }
                    timeline_data['detection_events'].append(event_data)
                    timeline_data['anomaly_types'].add(event.anomaly_type)
            except Exception as e:
                logger.error(f"Error loading detection timeline for {run_id}: {e}")
        
        # Calculate time range
        all_times = []
        for event in timeline_data['ground_truth_events']:
            all_times.extend([event['timestamp'], event['end_time']])
        for event in timeline_data['detection_events']:
            all_times.append(event['timestamp'])
        
        if all_times:
            timeline_data['time_range'] = {
                'start': min(all_times),
                'end': max(all_times)
            }
        
        # Convert set to list for JSON serialization
        timeline_data['anomaly_types'] = list(timeline_data['anomaly_types'])
        
        return timeline_data
    
    def _get_run_metrics(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Get evaluation metrics for a run"""
        run_dir = self.data_dir / run_id
        eval_file = run_dir / 'evaluation_results.json'
        
        if not eval_file.exists():
            return None
        
        try:
            return load_evaluation_results(str(eval_file))
        except Exception as e:
            logger.error(f"Error loading evaluation metrics for {run_id}: {e}")
            return None
    
    def _get_run_events(self, run_id: str) -> Optional[Dict[str, Any]]:
        """Get all events (GT + detections) for a run"""
        timeline_data = self._get_run_timeline(run_id)
        if not timeline_data:
            return None
        
        return {
            'ground_truth': timeline_data['ground_truth_events'],
            'detections': timeline_data['detection_events'],
            'summary': {
                'total_gt_events': len(timeline_data['ground_truth_events']),
                'total_detections': len(timeline_data['detection_events']),
                'time_range': timeline_data['time_range'],
                'anomaly_types': timeline_data['anomaly_types']
            }
        }
    
    def _get_screenshot_path(self, run_id: str, filename: str) -> Optional[Path]:
        """Get path to screenshot file"""
        # Secure the filename
        filename = secure_filename(filename)
        
        run_dir = self.data_dir / run_id
        screenshot_path = run_dir / 'screenshots' / filename
        
        # Check if file exists and is within the expected directory
        if screenshot_path.exists() and screenshot_path.is_file():
            return screenshot_path
        
        return None
    
    def _compare_runs(self, run_ids: List[str]) -> Dict[str, Any]:
        """Compare multiple runs"""
        comparison_data = {
            'runs': [],
            'metrics_comparison': {},
            'anomaly_type_comparison': {}
        }
        
        for run_id in run_ids:
            run_info = self._get_run_info(run_id)
            metrics = self._get_run_metrics(run_id)
            
            if run_info:
                run_data = {
                    'id': run_id,
                    'info': run_info,
                    'metrics': metrics
                }
                comparison_data['runs'].append(run_data)
        
        # Build metrics comparison
        if comparison_data['runs']:
            metrics_keys = ['precision', 'recall', 'f1_score']
            for key in metrics_keys:
                comparison_data['metrics_comparison'][key] = []
                for run in comparison_data['runs']:
                    if run['metrics'] and 'overall_metrics' in run['metrics']:
                        value = run['metrics']['overall_metrics'].get(key, 0)
                        comparison_data['metrics_comparison'][key].append({
                            'run_id': run['id'],
                            'value': value
                        })
        
        return comparison_data
    
    def run(self, host: str = '127.0.0.1', port: int = 5000, debug: bool = False):
        """Run the Flask application"""
        logger.info(f"Starting GADS Web UI on {host}:{port}")
        self.app.run(host=host, port=port, debug=debug)


def create_app(data_dir: str = "./runs") -> Flask:
    """
    Factory function to create Flask app instance.
    
    Args:
        data_dir: Directory containing run data
        
    Returns:
        Flask application instance
    """
    gads_app = GADSWebApp(data_dir)
    return gads_app.app


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='GADS Web UI')
    parser.add_argument('--data-dir', default='./runs',
                       help='Directory containing run data')
    parser.add_argument('--host', default='127.0.0.1',
                       help='Host to bind to')
    parser.add_argument('--port', type=int, default=5000,
                       help='Port to bind to')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode')
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO if not args.debug else logging.DEBUG,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create and run app
    app = GADSWebApp(args.data_dir)
    app.run(host=args.host, port=args.port, debug=args.debug)