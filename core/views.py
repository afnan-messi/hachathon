from django.shortcuts import render
from django.http import JsonResponse
import cv2
import numpy as np

def home(request):
    return render(request, 'index.html')

def predict_frame(request):
    print(">>> predict_frame called!")
    if request.method == 'POST':
        print(">>> POST request received!")
        if 'file' not in request.FILES:
            print(">>> Error: No image selected in POST")
            return JsonResponse({'error': 'No image selected'}, status=400)
            
        try:
            file_obj = request.FILES['file']
            print(f">>> File received: {file_obj.name}")
            
            # Read image bytes via numpy and decode with opencv
            file_bytes = np.frombuffer(file_obj.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            if img is None:
                print(">>> Error: Invalid image format.")
                return JsonResponse({'error': 'Invalid image format.'}, status=400)
                
            # 1. Preprocessing and Visibility (Brightness)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            brightness = float(np.mean(gray))
            low_visibility = brightness < 80
            
            # 2. Extract ROI (bottom half representing road)
            height, width = gray.shape
            roi = gray[int(height * 0.5):height, :]
            blur_roi = cv2.GaussianBlur(roi, (5, 5), 0)
            
            # 3. Base Drivable Area estimation and Road Detection
            # Threshold approximation for road-like pixels (gray intensity 50 to 180)
            road_mask = cv2.inRange(blur_roi, 50, 180)
            road_pixels = cv2.countNonZero(road_mask)
            total_pixels = roi.shape[0] * roi.shape[1]
            base_drivable_area = float((road_pixels / total_pixels) * 100) if total_pixels > 0 else 0.0
            
            # Use edge/line detection (lane-like patterns)
            edges_for_lanes = cv2.Canny(blur_roi, 50, 150)
            lines = cv2.HoughLinesP(edges_for_lanes, 1, np.pi/180, threshold=50, minLineLength=40, maxLineGap=20)
            has_lanes = lines is not None and len(lines) > 0
            
            # Check if road is detected (at least 15% drivable area, or has lane lines with at least 5% area)
            is_road_detected = base_drivable_area > 15.0 or (has_lanes and base_drivable_area > 5.0)
            print(f">>> Road check: base_drivable_area={base_drivable_area:.2f}%, has_lanes={has_lanes} -> is_road_detected={is_road_detected}")
            
            if not is_road_detected:
                print(">>> EARLY EXIT: No drivable road detected!")
                return JsonResponse({
                    'drivable_area': 0.0,
                    'brightness': float(f"{brightness:.1f}"),
                    'risk': 'HIGH',
                    'risk_level': 'HIGH',
                    'risk_score': 100,
                    'alerts': ["🚫 No drivable road detected"]
                })

            # Improve accuracy: Only detect issues near or inside road region to ignore surroundings
            kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (30, 30))
            valid_road_area = cv2.dilate(road_mask, kernel_dilate, iterations=2)
            
            # 4. Surface Damage: Potholes (large dark patches inside valid road area)
            dark_mask = cv2.inRange(blur_roi, 0, 45)
            dark_mask_in_road = cv2.bitwise_and(dark_mask, dark_mask, mask=valid_road_area)
            contours, _ = cv2.findContours(dark_mask_in_road, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            pothole_detected = False
            pothole_count = 0
            for cnt in contours:
                if cv2.contourArea(cnt) > 1000:
                    pothole_detected = True
                    pothole_count += 1
            
            # 5. Surface Damage: Cracks (Edge detection using Canny)
            edges = cv2.Canny(blur_roi, 50, 150)
            road_edges = cv2.bitwise_and(edges, edges, mask=road_mask)
            edge_pixels = cv2.countNonZero(road_edges)
            edge_density = edge_pixels / road_pixels if road_pixels > 0 else 0
            
            cracks_detected = edge_density > 0.015
            
            # 6. Surface Roughness (Variance & High edge density on road only)
            road_pixels_vals = blur_roi[road_mask == 255]
            if len(road_pixels_vals) > 0:
                surface_variance = np.var(road_pixels_vals)
            else:
                surface_variance = 0
                
            uneven_surface = edge_density > 0.04 or surface_variance > 3000
            
            # 7. Obstructions (Large non-road anomalous regions inside valid road area)
            non_road_mask = cv2.bitwise_not(road_mask)
            obs_search_area = cv2.bitwise_and(non_road_mask, non_road_mask, mask=valid_road_area)
            obs_contours, _ = cv2.findContours(obs_search_area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            obstruction_detected = False
            obstruction_count = 0
            for cnt in obs_contours:
                if cv2.contourArea(cnt) > 5000:
                    obstruction_detected = True
                    obstruction_count += 1
                    
            # 8. Risk Scoring & Adjust Drivable Area
            risk = 0
            alerts = []
            drivable_area_penalty = 0.0
            
            if pothole_detected:
                risk += 30
                alerts.append("⚠️ Pothole detected")
                drivable_area_penalty += 5 * pothole_count
                
            if cracks_detected:
                risk += 20
                alerts.append("⚠️ Cracks detected")
                drivable_area_penalty += 5
                
            if uneven_surface:
                risk += 20
                alerts.append("⚠️ Rough road surface")
                drivable_area_penalty += 10
                
            if low_visibility:
                risk += 20
                alerts.append("⚠️ Low visibility")
                drivable_area_penalty += 10
                
            if obstruction_detected:
                alerts.append("⚠️ Obstruction detected")
                drivable_area_penalty += 10 * obstruction_count
                
            # Improve drivable area calculation based on detected issues
            drivable_area = float(base_drivable_area) - float(drivable_area_penalty)
            drivable_area = float(max(0.0, min(100.0, drivable_area)))
            
            if drivable_area < 50:
                risk += 25
                alerts.append("⚠️ Low drivable area")
                
            # 9. Classify Risk Level
            if risk >= 60:
                risk_level = "HIGH"
            elif risk >= 30:
                risk_level = "MEDIUM"
            else:
                risk_level = "LOW"
                if not alerts:
                    alerts.append("✅ Clear path ahead")
                    
            # 10. Final JSON Output
            print(f">>> Final result: Drivable Area={drivable_area}%, Risk={risk_level} ({risk}), Alerts={alerts}")
            return JsonResponse({
                'drivable_area': round(float(drivable_area), 1),
                'brightness': float(f"{brightness:.1f}"),
                'risk': risk_level,
                'risk_level': risk_level, # Kept for UI backwards compatibility
                'risk_score': risk,
                'alerts': alerts
            })
            
        except Exception as e:
            return JsonResponse({'error': f'Failed processing image: {str(e)}'}, status=500)
            
    return JsonResponse({'error': 'Method not allowed'}, status=405)
